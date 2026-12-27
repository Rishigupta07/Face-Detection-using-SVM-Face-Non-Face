from pathlib import Path
import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("dataset")
OUT_PATH = Path("artifacts/svm_model.joblib")

MODEL_NAME = "clip-ViT-B-32"
IMG_SIZE = (224, 224)

embedder = SentenceTransformer(MODEL_NAME)

paths, labels = [], []
for label, folder in [(1, "face"), (0, "non_face")]:
    folder_path = DATA_DIR / folder
    if not folder_path.exists():
        continue
    for p in sorted(folder_path.rglob("*")):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            paths.append(str(p))
            labels.append(label)

if not paths:
    raise RuntimeError("No images found in dataset/face or dataset/non_face")

images = []
valid_labels = []
for p, y_val in zip(paths, labels):
    try:
        with Image.open(p) as im:
            img = im.convert("L").resize(IMG_SIZE).convert("RGB")
            images.append(img)
            valid_labels.append(y_val)
    except Exception:
        continue

X = embedder.encode(
    images,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
)
y = np.array(valid_labels)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced")),
])
clf.fit(X_train, y_train)

preds = clf.predict(X_val)
print("Confusion Matrix:\n", confusion_matrix(y_val, preds))
print(classification_report(y_val, preds, digits=3))

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(
    {
        "embedder": MODEL_NAME,
        "img_size": IMG_SIZE,
        "preprocessing": "grayscale_resize_rgb",
        "clf": clf,
    },
    OUT_PATH,
)
print(f"Saved model bundle to {OUT_PATH}")