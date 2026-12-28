# 👤 Face Detection using SVM (Face vs. Non-Face)

A Streamlit web application for classifying **face** vs. **non-face** images using a balanced dataset of **3,000 images** (1,500 Face / 1,500 Non-Face).

Instead of basic pixel matching, it uses dense visual embeddings (`clip-ViT-B-32`) paired with a scikit-learn **RBF SVM** pipeline (`StandardScaler` + `SVC`) for accurate binary image classification.

🚀 **Live Demo:** [Face vs. Non-Face Detector](https://face-detection-using-svm-face-non-face-ye8uedx3b8s2pnmoqf3em5.streamlit.app)

---

## 🚀 Features

- Classify uploaded images or live camera captures as **Face** or **Non-Face**
- Displays prediction confidence with an adjustable probability threshold (default `0.50`)
- Automatic preprocessing: EXIF orientation fix, optional square center-crop (`0.70` ratio in camera mode), grayscale conversion, resize (`224x224`), and RGB conversion
- Fast local inference using pre-extracted CLIP embeddings and a saved SVM model bundle (`artifacts/svm_model.joblib`)
- Clean, interactive Streamlit UI with no external API keys required

---

## 🧠 Tech Stack

- Python
- CLIP (`clip-ViT-B-32` via Sentence-Transformers / PyTorch)
- scikit-learn (`StandardScaler` + RBF `SVC`)
- joblib (model serialization)
- Streamlit for UI

---

## 🗂 Dataset

Balanced binary dataset of **3,000 images** (**1,500 face** and **1,500 non-face**), organized locally under `dataset/face/` and `dataset/non_face/` (ignored by Git via `.gitignore`).

### Face (1,500 images)
- ~750 images: **UTKFace** (human faces across age groups)  
  Source: [Kaggle](https://www.kaggle.com/datasets/jangedoo/utkface-new)
- ~750 images: **Animal Faces**  
  Source: [Kaggle](https://www.kaggle.com/datasets/andrewmvd/animal-faces)

### Non-Face (1,500 images)
- **Caltech 256 Image Dataset**  
  Source: [Kaggle](https://www.kaggle.com/datasets/jessicali9530/caltech256)
- **Stanford Car Dataset by Classes Folder**  
  Source: [Kaggle](https://www.kaggle.com/datasets/jutrera/stanford-car-dataset-by-classes-folder)
- **Intel Image Classification**  
  Source: [Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)

> *Note: Please review each external dataset's original license separately; third-party datasets are not covered by this repository's MIT License.*

---


## 🛠 How to Run Locally

1. Clone the repository:
```powershell
git clone https://github.com/Rishigupta07/Face-Detection-using-SVM-Face-Non-Face.git
cd Face-Detection-using-SVM-Face-Non-Face
```

2. Create and activate a virtual environment (Windows PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. Install requirements:
```powershell
pip install -r requirements.txt
```

4. Train the model (generates `artifacts/svm_model.joblib` locally):
```powershell
python train_svm_embeddings.py
```

5. Run the Streamlit app:
```powershell
streamlit run app.py
```

---


## 📸 Screenshots

### Face Detection
![Face Detection](screenshots/face_detected.png)

### Non-Face Detection
![Non-Face Detection](screenshots/non_face_detected.png)

### Camera Mode
![Camera Mode](screenshots/camera_mode.png)

---

## ✍️ Author

**Rishi Gupta**  
GitHub: [Rishigupta07](https://github.com/Rishigupta07)

---