# Emotion Detection Using Machine Learning

A mini project that detects human emotions from facial expressions using
classic Computer Vision + Machine Learning (no deep learning required).

**Tech stack:** Python, OpenCV, NumPy, scikit-learn

## How it works (Pipeline)

```
Image / Webcam Frame
        |
        v
1. PREPROCESSING (preprocess.py)
   - Convert to grayscale
   - Detect face (Haar Cascade) and crop
   - Resize to 64x64
   - Histogram equalization
        |
        v
2. FEATURE EXTRACTION (feature_extraction.py)
   - HOG (Histogram of Oriented Gradients) descriptor
        |
        v
3. CLASSIFICATION (train_model.py / predict.py)
   - StandardScaler + SVM (Support Vector Machine)
   - Predicts: angry, happy, neutral, sad, surprise
```

## Project Structure

```
emotion_detection_ml/
├── requirements.txt
├── utils.py                # Shared constants & helper functions
├── generate_dataset.py     # Creates a sample synthetic dataset
├── preprocess.py            # Loading & preprocessing images
├── feature_extraction.py   # HOG feature extraction
├── train_model.py          # Trains and evaluates the SVM model
├── predict.py               # Predicts emotion for a single image
├── webcam_demo.py           # Real-time webcam demo
├── dataset/                  # Training images (generated)
├── models/                   # Saved model files (generated)
├── test_images/              # Place test images here
└── output/                    # Annotated prediction outputs
```

## Setup

1. **Create a virtual environment (recommended)**

```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

## Quick Start (runs out of the box)

This project ships with a script that generates a small **synthetic
sample dataset** of cartoon faces (different eyes/eyebrows/mouth shapes
per emotion). This lets you run the entire pipeline immediately to see
it working end-to-end.

### Step 1 — Generate the sample dataset

```bash
python generate_dataset.py --samples-per-class 150
```

This creates `dataset/angry`, `dataset/happy`, `dataset/neutral`,
`dataset/sad`, `dataset/surprise`, each containing 150 generated
64x64 grayscale face images.

### Step 2 — Train the model

```bash
python train_model.py
```

This will:
- Load and preprocess all images
- Extract HOG features
- Split into train/test sets
- Train an SVM classifier
- Print accuracy + classification report
- Save `models/emotion_model.pkl`, `models/scaler.pkl`,
  `models/label_encoder.pkl`, and `models/confusion_matrix.png`

### Step 3 — Predict on a single image

```bash
python predict.py --image test_images/sample.png
```

Add `--use-face-detection` if your image contains a real photo with a
face to detect/crop (the synthetic faces don't need this flag, since
Haar Cascade is trained for real human faces, not cartoon drawings).

```bash
python predict.py --image my_photo.jpg --use-face-detection
```

This prints the predicted emotion + class probabilities, and saves an
annotated image to `output/prediction_result.png`.

### Step 4 — Real-time webcam demo

```bash
python webcam_demo.py
```

Opens your webcam, detects faces, and overlays the predicted emotion
in real time. Press `q` to quit.

> Note: webcam access requires a local machine with a camera and a
> display (won't work in headless/server environments).

## Using a Real Dataset (Recommended for better accuracy)

The synthetic dataset is meant for demonstration/testing of the
pipeline. For a real mini-project submission with meaningful accuracy
on real human faces, replace the synthetic data with a real dataset
such as:

- **FER-2013** (Kaggle): https://www.kaggle.com/datasets/msambare/fer2013
- **CK+ (Extended Cohn-Kanade)**

Steps to use your own dataset:

1. Delete the generated `dataset/` folder (or back it up).
2. Create folders matching the emotion names in `utils.py`:
   `dataset/angry/`, `dataset/happy/`, `dataset/neutral/`,
   `dataset/sad/`, `dataset/surprise/`
3. Place grayscale (or color — they'll be converted automatically)
   face images into the matching folders.
4. Run training with face detection enabled:

```bash
python train_model.py --use-face-detection
```

You can also tune the SVM:

```bash
python train_model.py --use-face-detection --kernel rbf --C 10 --gamma scale
```

## Customizing Emotion Classes

Edit the `EMOTIONS` list in `utils.py`:

```python
EMOTIONS = ["angry", "happy", "neutral", "sad", "surprise"]
```

Make sure your `dataset/` folder has a matching subfolder for each
class, then re-run `generate_dataset.py` (if using synthetic data) or
add your own images, followed by `train_model.py`.

## Troubleshooting

- **"No images found" error**: Run `python generate_dataset.py` first,
  or check that `dataset/<emotion>/` folders contain images.
- **Low accuracy on real photos**: Use a larger, more diverse dataset
  (e.g. FER-2013), enable `--use-face-detection`, and try
  `--kernel rbf --C 10`.
- **Webcam doesn't open**: Try a different `--camera` index (0, 1, 2...)
  or check OS camera permissions.
- **OpenCV import errors on Linux**: install system dependencies:
  `sudo apt-get install libgl1 libglib2.0-0`

## How the Synthetic Dataset Works

`generate_dataset.py` draws simple cartoon faces where the eyebrows
and mouth shapes differ characteristically per emotion (e.g. upward
curved mouth = happy, downward = sad, raised brows + round mouth =
surprise), plus random rotation/noise for variation. This gives the
classifier a learnable pattern so the whole pipeline (training,
evaluation, prediction) produces meaningful results without needing
an external download — great for testing the project quickly before
plugging in a real dataset.

## License / Academic Use

Free to use and modify for academic mini-projects, coursework, and
learning purposes.
