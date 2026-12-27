from pathlib import Path
import joblib
import numpy as np
from PIL import Image, ImageOps
from sentence_transformers import SentenceTransformer

DEFAULT_BUNDLE = Path("artifacts/svm_model.joblib")
_CACHE = {}


def _load_bundle(bundle_path=DEFAULT_BUNDLE):
    key = str(Path(bundle_path).resolve())
    if key not in _CACHE:
        bundle = joblib.load(key)
        embedder = SentenceTransformer(bundle["embedder"])
        size = tuple(bundle.get("img_size", (224, 224)))
        preprocessing = bundle.get("preprocessing", "grayscale_resize_rgb")
        _CACHE[key] = (bundle["clf"], embedder, size, preprocessing)
    return _CACHE[key]


def _face_prob_index(clf) -> int:
    classes = list(getattr(clf, "classes_", []))
    for target in (1, "1", "FACE", "face", True):
        if target in classes:
            return classes.index(target)
    if len(classes) == 2:
        return 1
    raise ValueError(f"Unsupported classifier classes_: {classes}")


def center_crop_square(image: Image.Image, ratio: float = 0.70) -> Image.Image:
    ratio = float(np.clip(ratio, 0.2, 1.0))
    w, h = image.size
    side = max(1, int(min(w, h) * ratio))
    left = (w - side) // 2
    top = (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def predict_image(
    image,
    threshold=0.5,
    bundle_path=DEFAULT_BUNDLE,
    center_crop_ratio=None,
):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    image = ImageOps.exif_transpose(image)
    if center_crop_ratio is not None:
        image = center_crop_square(image, ratio=center_crop_ratio)

    clf, embedder, size, _ = _load_bundle(bundle_path)
    img = image.convert("L").resize(size).convert("RGB")
    emb = embedder.encode([img], normalize_embeddings=True)

    probs = clf.predict_proba(emb)[0]
    face_idx = _face_prob_index(clf)
    prob_face = float(probs[face_idx])
    label = "FACE" if prob_face >= threshold else "NON-FACE"
    return label, prob_face