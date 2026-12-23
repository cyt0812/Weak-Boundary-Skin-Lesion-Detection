# Weak Boundary Guided Skin Lesion Detection System

A research project for skin lesion image analysis using deep learning. The system implements a three-stage pipeline: lesion segmentation (MALUNet), disease classification (Basic CNN on ISIC 2017 3-class and ISIC 2018 7-class), and segmentation-guided fusion classification (MB-DCNN with RGB + mask input).

The system includes a FastAPI backend serving all models and a React web interface for image upload, inference, and experiment evaluation.

> **Current status:** All three pipeline stages have been trained and evaluated. The web application supports image upload, model selection, segmentation inference, and displays real experiment results on the Evaluation page.

## 1. Project Overview

Skin lesion analysis can involve both lesion segmentation and disease classification. Segmentation identifies the lesion region, while classification predicts the lesion category from an image.

This project implements a three-stage pipeline:

- **Step 1 — Lesion Segmentation (MALUNet):** Segments the lesion region from a dermoscopic image using MALUNet (Multi-Attention Lightweight UNet). Trained on ISIC 2018 with Dice 88.06%.
- **Step 2 — Classification Baseline (Basic CNN):** Classifies an RGB skin lesion image into either three ISIC 2017 categories (MEL/NV/BKL) or seven ISIC 2018 categories (MEL/NV/BCC/AKIEC/BKL/DF/VASC).
- **Step 3 — Segmentation-Guided Fusion (MB-DCNN):** Feeds both RGB image and segmentation mask into an MB-DCNN (Xception-based) classifier on ISIC 2017. Experiment compared RGB-only vs RGB+Mask.
- **Backend API:** FastAPI loads both classification models and the MALUNet segmentation model, serving predictions via REST endpoints.
- **Web interface:** React + Vite for image upload, model selection, segmentation display, and experiment evaluation.

## 2. Current Features

- **Lesion segmentation (MALUNet):** Binary mask output with red overlay visualization.
- **Seven-class skin lesion classification (ISIC 2018):** Basic CNN, test Macro-F1 0.4514, AUC 0.8888.
- **Three-class skin lesion classification (ISIC 2017):** Basic CNN, test Macro-F1 0.4531, AUC 0.6597.
- **Segmentation-guided fusion (MB-DCNN):** RGB-only vs RGB+Mask comparison on ISIC 2017.
- **Dual-model backend:** Both classification models loaded at startup, selectable via `model_name`.
- **Model selector dropdown:** 7-class vs 3-class in the web interface.
- **Data augmentation experiment:** hflip/vflip/rotate/color jitter tested, no net improvement found.
- **CPU-compatible model inference.**
- **Image upload through a React web interface.**
- **FastAPI health-check, prediction, segmentation, and metrics endpoints.**
- **Evaluation page:** Displays real experiment results for all three pipeline stages.
- **Training and evaluation scripts** for both classification baselines.

## 3. Classification Categories

### ISIC 2017 (3-class)

| Code | Description |
|---|---|
| MEL | Melanoma |
| NV | Melanocytic nevus |
| BKL | Benign keratosis-like lesions |

These categories follow the ISIC 2017 Task 3 classification labels.

### ISIC 2018 (7-class)

| Code | Description |
|---|---|
| MEL | Melanoma |
| NV | Melanocytic nevus |
| BCC | Basal cell carcinoma |
| AKIEC | Actinic keratoses and intraepithelial carcinoma / Bowen's disease |
| BKL | Benign keratosis-like lesions |
| DF | Dermatofibroma |
| VASC | Vascular lesions |

These categories follow the ISIC 2018 Task 3 classification labels.

## 4. Technology Stack

- **Programming language:** Python
- **Deep learning:** PyTorch
- **Image processing:** Pillow and NumPy
- **Data handling and evaluation:** pandas and scikit-learn
- **Backend:** FastAPI and Uvicorn
- **Frontend:** React and Vite
- **Development environment:** Conda
- **Version control:** Git and GitHub

The current application uses CPU inference. GPU acceleration is not required to run the classification API.

## 5. Project Structure

```text
Skin-Lesion-Detection/
├── backend/
│   └── main.py
├── frontend/
│   ├── package.json
│   ├── package-lock.json
│   └── src/
├── src/                           # Classification scripts (your contribution)
│   ├── classification_dataset.py
│   ├── classification_model.py
│   ├── train_classification_cpu.py
│   ├── evaluate_classification_cpu.py
│   ├── evaluate_classification_aug.py
│   ├── prepare_isic2017_labels.py
│   ├── train_isic2017.py
│   ├── evaluate_isic2017.py
│   └── compute_auc.py
├── MALUNet/                        # Segmentation model (teammate: Xintong)
│   ├── models/malunet.py
│   ├── train.py
│   └── engine.py
├── MB-DCNN-ISIC2017-Reproduction/  # Fusion model (teammate: Jiayi/Xintong)
│   ├── net/models.py
│   ├── net/xception.py
│   └── mbdcnn_pipeline.py
├── datasets/
│   ├── ISIC2018/
│   │   └── classification/
│   └── ISIC2017/
│       ├── images/
│       └── splits/
├── outputs/
│   └── classification/
├── requirements.txt
├── .gitignore
└── README.md
```

The exact contents of some directories may change as development continues. Datasets, trained checkpoints, and generated training outputs are stored locally and are excluded from Git.

## 6. Requirements

The project was developed and tested in a Windows environment with Python 3.10 and Node.js.

Required tools:

- Git
- Miniconda or Anaconda
- Python 3.10
- Node.js and npm

Python dependencies are listed in `requirements.txt`. Frontend dependencies are managed through `frontend/package.json` and `frontend/package-lock.json`.

## 7. Setup

### 7.1 Open the project directory

Open Anaconda Prompt or Command Prompt and navigate to the project root:

```bat
cd /d D:\GraduationProject\Skin-Lesion-Detection
```

Activate the existing Conda environment:

```bat
conda activate skin-lesion
```

Check Python:

```bat
python --version
```

### 7.2 Install Python dependencies

Run the following command from the project root:

```bat
python -m pip install -r requirements.txt
```

Verify the installation:

```bat
python -m pip check
```

The command should report that there are no broken requirements.

**Note:** PyTorch installation packages can differ between CPU and CUDA builds. If setting up a new environment, install a compatible PyTorch build for the intended hardware and verify it before training or inference.

### 7.3 Install frontend dependencies

Open a second terminal and navigate to the frontend directory:

```bat
cd /d D:\GraduationProject\Skin-Lesion-Detection\frontend
```

Install the locked frontend dependencies:

```bat
npm ci
```

Check the installed packages:

```bat
npm ls --depth=0
```

## 8. Dataset Preparation

The classification pipeline uses two datasets: ISIC 2017 Task 3 (3-class) and ISIC 2018 Task 3 (7-class).

### 8.1 ISIC 2017 (3-class)

Prepare the local dataset using the following layout:

```text
datasets/ISIC2017/
├── images/
│   ├── ISIC_0000000.jpg
│   └── ... (2750 images total)
└── splits/
    ├── classification_labels.csv
    ├── train_labeled.csv
    ├── val_labeled.csv
    └── test_labeled.csv
```

If the label table has not been generated from the original ISIC 2017 ground-truth CSVs, run:

```bat
python src\prepare_isic2017_labels.py
```

### 8.2 ISIC 2018 (7-class)

Prepare the local dataset using the following layout:

```text
datasets/ISIC2018/classification/
├── images/
│   └── ISIC2018_Task3_Training_Input/
├── ground_truth/
│   └── ISIC2018_Task3_Training_GroundTruth/
│       └── ISIC2018_Task3_Training_GroundTruth.csv
└── splits/
    ├── classification_labels.csv
    ├── train_cls.txt
    ├── val_cls.txt
    └── test_cls.txt
```

If the label table has not been generated, run:

```bat
python src\generate_classification_labels.py
```

If the split files do not exist, generate them with:

```bat
python src\generate_classification_split.py
```

The dataset is not included in this repository. Obtain it from the official dataset source and follow its terms of use.

## 9. Train the Classification Model

### 9.1 ISIC 2017 (3-class)

Activate the `skin-lesion` environment and run the command from the project root:

```bat
python src\train_isic2017.py
```

The current training configuration includes:

- Input size: 256 × 256 pixels
- Input channels: 3 (RGB)
- Batch size: 16
- Maximum epochs: 30
- Optimizer: AdamW
- Initial learning rate: 0.001
- Learning rate schedule: ReduceLROnPlateau
- Early stopping: patience = 6 epochs on validation Macro-F1
- Random seed: 42
- Loss function: weighted cross-entropy
- Model selection: validation Macro-F1

The best checkpoint is saved to:

```text
outputs/classification/isic2017_best.pth
```

### 9.2 ISIC 2018 (7-class)

```bat
python src\train_classification_cpu.py
```

The configuration is the same as above, but with 7 output classes (MEL/NV/BCC/AKIEC/BKL/DF/VASC) and the ISIC 2018 dataset. Optional data augmentation (hflip, vflip, rotate ±180°, color jitter) is available via `augment=True`. The best checkpoint is saved to:

```text
outputs/classification/classification_rgb_best_macro_f1.pth
```

Training logs are saved locally in the same output directory.

## 10. Evaluate the Classification Model

### 10.1 ISIC 2017 (3-class)

Run the evaluation script from the project root:

```bat
python src\evaluate_isic2017.py
```

### 10.2 ISIC 2018 (7-class)

```bat
python src\evaluate_classification_cpu.py
```

To evaluate the augmented model:

```bat
python src\evaluate_classification_aug.py
```

Useful evaluation metrics include:

- Accuracy
- Macro Precision
- Macro Recall
- Macro-F1
- Per-class precision, recall, and F1-score
- Confusion matrix

Because the dataset has imbalanced classes, Accuracy should be considered alongside Macro-F1 and per-class results.

For fair evaluation, do not use test-set results to select model checkpoints or tune training parameters.

## 10.3 Experiment Results

### Step 1 — MALUNet Segmentation (ISIC 2018 Test)

| Metric | Value |
|---|---|
| Dice (F1) | 88.06% |
| IoU | 78.66% |
| Pixel Accuracy | 93.97% |
| Sensitivity | 91.31% |
| Specificity | 94.83% |

ISIC 2017 Validation: Dice 84.24%, IoU 72.76%.

### Step 2 — Basic CNN Classification

| Dataset | Classes | Test Accuracy | Test Macro-F1 | Test Macro-AUC | Val Macro-F1 | Best Epoch |
|---|---|---|---|---|---|---|
| ISIC 2017 | 3 | 53.33% | 0.4531 | 0.6597 | 0.6292 | 10 |
| ISIC 2018 | 7 | 61.88% | 0.4514 | 0.8888 | 0.4050 | 24 |

Data augmentation was tested on ISIC 2018 (hflip/vflip/rotate/color jitter), but showed no net improvement (Macro-F1 0.4485 vs 0.4514 baseline, Accuracy 56.22% vs 61.88%). The non-augmented baseline was retained as the final model.

### Step 3 — Segmentation-Guided Fusion (MB-DCNN, ISIC 2017 Test)

| Model | Accuracy | Macro-F1 | MEL Recall |
|---|---|---|---|
| RGB-only | 79.67% | 0.7241 | 60/117 |
| RGB + MALUNet Mask | 80.17% | 0.7153 | 49/117 |

**Conclusion:** Mask-guided fusion did not improve Macro-F1 (72.41% → 71.53%) and reduced melanoma recall. Simple channel concatenation does not effectively leverage weak boundary information. This negative result is documented for future research on more refined boundary-aware fusion mechanisms.

## 11. Run the Application

The application uses separate frontend and backend development servers. Start both servers and keep their terminal windows open.

### 11.1 Start the backend

In the first terminal, navigate to the project root and activate the Conda environment:

```bat
cd /d D:\GraduationProject\Skin-Lesion-Detection
conda activate skin-lesion
```

Make sure the trained checkpoint exists at:

```text
outputs/classification/classification_rgb_best_macro_f1.pth
```

Start FastAPI:

```bat
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

The backend API will be available at:

- API base URL: `http://127.0.0.1:8000`
- Interactive API documentation: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

Open the health-check URL in a browser. The response should indicate that the service is running and show whether the model has loaded.

### 11.2 Start the frontend

In a second terminal:

```bat
cd /d D:\GraduationProject\Skin-Lesion-Detection\frontend
npm run dev
```

Vite normally serves the development application at:

```text
http://localhost:5173/
```

Open this URL in a browser, upload a supported skin lesion image, and review the prediction results.

The frontend development server and backend API must both be running for image prediction to work.

### 11.3 Test the prediction API

Open:

```text
http://127.0.0.1:8000/docs
```

Find the `POST /api/predict` endpoint, select an image file, optionally set `model_name` to `isic2018` (default, 7-class) or `isic2017` (3-class), and execute the request.

The endpoint returns the predicted class, class scores, model name, number of classes, model epoch, input size, and a research-use notice.

Available API endpoints:

- `GET /api/health` — status of all loaded models (classification + segmentation)
- `POST /api/predict` — classify an uploaded image (with `model_name`: `isic2018` or `isic2017`)
- `POST /api/segment` — MALUNet lesion segmentation (binary mask + red overlay)
- `GET /api/metrics` — real evaluation results for all three pipeline stages

The current API accepts image uploads up to 10 MB.

## 12. Model and Data Management

The following files are intentionally excluded from version control:

- Local datasets
- Trained model checkpoints
- Generated training outputs
- Python virtual environments
- Frontend dependencies and build artifacts
- Local environment configuration files

In particular, `outputs/` is ignored by Git. Therefore, cloning the repository does not automatically provide the trained checkpoint required by the backend.

To run inference on another machine, prepare the dataset and train the model or obtain the corresponding checkpoint through an appropriate, authorized distribution method.

Do not commit large datasets, private files, or model weights accidentally.

## 13. Current Limitations and Future Work

### Completed

1. ✅ Lesion segmentation baseline (MALUNet, Dice 88.06% on ISIC 2018).
2. ✅ Classification baseline on two datasets (ISIC 2018 7-class, ISIC 2017 3-class).
3. ✅ Segmentation-guided fusion experiment (MB-DCNN, RGB vs RGB+Mask).
4. ✅ Web application with image upload, model selection, and evaluation display.
5. ✅ Real experiment results integrated into the Evaluation page.

### Limitations

1. **Basic CNN is simple:** Classification Macro-F1 ~0.45, limited by the lightweight 4-layer architecture on CPU.
2. **Mask-guided fusion did not help:** Simple channel concatenation of MALUNet mask did not improve classification (negative result).
3. **MEL detection is weak:** ISIC 2017 MEL AUC 0.4935 (near random), indicating melanoma is difficult for the basic CNN.
4. **SAM2UNet pruning/distillation not implemented:** Task brief mentioned exploring SAM2UNet, but GPU resources were unavailable. MALUNet serves as the lightweight baseline instead.

### Future Work

1. Explore more refined boundary-aware fusion (attention weighting, boundary-specific loss).
2. Implement SAM2UNet pruning/distillation when GPU resources become available.
3. Improve melanoma detection with class-balanced loss or focal loss.
4. Expand the web interface with real-time segmentation visualization.

## 14. Medical Disclaimer

This project is intended for academic research and software development only. It is not a medical device and must not be used to diagnose skin conditions or guide treatment.

The model's predicted class and scores are experimental outputs. The scores are not calibrated clinical probabilities and should not be interpreted as a measure of medical certainty.

## 15. License and Dataset Attribution

Check the licenses of the source code, pretrained models, and datasets before redistributing them.

If no project license has been selected, do not assume that the repository is licensed for unrestricted reuse. Add an appropriate license and dataset attribution once the applicable requirements have been confirmed.
