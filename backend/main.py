
import io
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.classification_model import SkinLesionClassifier
from src.malunet_inference import load_malunet, segment_image


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATHS = {
    "isic2018": (
        PROJECT_ROOT / "outputs" / "classification"
        / "classification_rgb_best_macro_f1.pth"
    ),
    "isic2017": (
        PROJECT_ROOT / "outputs" / "classification"
        / "isic2017_best.pth"
    ),
}

DEVICE = torch.device("cpu")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title="Skin Lesion Detection API",
    description=(
        "Research prototype for multi-class skin lesion "
        "classification and MALUNet lesion segmentation."
    ),
    version="0.3.0",
)

# Allow the local Vite development server to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Classification model state: dict keyed by model name
models = {}
model_info = {}

# Segmentation model state
segmentation_model = None
segmentation_load_error = None


def _load_one_model(name: str, path: Path):
    """Load a single checkpoint into models[name]."""
    global models, model_info

    if not path.is_file():
        raise RuntimeError(f"Checkpoint not found for {name}: {path}")

    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)

    m = SkinLesionClassifier(num_classes=int(checkpoint["num_classes"]))
    m.load_state_dict(checkpoint["model_state_dict"])
    m.to(DEVICE)
    m.eval()

    models[name] = m
    model_info[name] = {
        "class_names": checkpoint["class_names"],
        "input_size": tuple(checkpoint["input_size"]),
        "epoch": int(checkpoint["epoch"]),
        "num_classes": int(checkpoint["num_classes"]),
    }


@app.on_event("startup")
def load_all_models():
    """Load both classification models at startup."""
    _load_one_model("isic2018", MODEL_PATHS["isic2018"])
    _load_one_model("isic2017", MODEL_PATHS["isic2017"])


def get_segmentation_model():
    """Load MALUNet once and reuse it for subsequent requests."""
    global segmentation_model, segmentation_load_error

    if segmentation_model is not None:
        return segmentation_model

    # Avoid repeatedly trying to load a checkpoint that already failed.
    if segmentation_load_error is not None:
        raise HTTPException(
            status_code=503,
            detail=f"MALUNet is unavailable: {segmentation_load_error}",
        )

    try:
        segmentation_model = load_malunet()
        return segmentation_model
    except Exception as exc:
        segmentation_load_error = str(exc)
        raise HTTPException(
            status_code=503,
            detail=f"Failed to load MALUNet: {exc}",
        ) from exc


def read_uploaded_image(content: bytes) -> Image.Image:
    """Decode an uploaded image and return an independent RGB image."""
    try:
        with Image.open(io.BytesIO(content)) as img:
            img.load()
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid supported image.",
        ) from exc


@app.get("/api/health")
def health():
    """Report the current status of all models."""
    return {
        "status": "ok",
        "classification_models_loaded": list(models.keys()),
        "classification_models": {
            name: {
                "num_classes": info["num_classes"],
                "classes": info["class_names"],
                "epoch": info["epoch"],
            }
            for name, info in model_info.items()
        },
        "segmentation_model_loaded": segmentation_model is not None,
        "segmentation_load_error": segmentation_load_error,
    }


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("isic2018"),
):
    """Predict skin lesion class using the selected model."""
    if model_name not in models:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{model_name}'. Available: {list(models.keys())}",
        )

    active_model = models[model_name]
    info = model_info[model_name]
    active_classes = info["class_names"]
    active_input_size = info["input_size"]
    active_epoch = info["epoch"]

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file.",
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image is too large. Maximum size is 10 MB.",
        )

    image = read_uploaded_image(content)

    image = image.resize(
        (active_input_size[1], active_input_size[0]),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(image, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1).contiguous().unsqueeze(0)

    with torch.no_grad():
        logits = active_model(tensor.to(DEVICE))
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_index = int(torch.argmax(probabilities).item())

    scores = [
        {
            "code": name,
            "score": round(float(probabilities[i].item()), 6),
            "percentage": round(
                float(probabilities[i].item()) * 100, 2
            ),
        }
        for i, name in enumerate(active_classes)
    ]

    return {
        "filename": os.path.basename(
            file.filename or "uploaded_image"
        ),
        "model_name": model_name,
        "predicted_class": active_classes[predicted_index],
        "model_score": round(
            float(probabilities[predicted_index].item()), 6
        ),
        "model_score_percentage": round(
            float(probabilities[predicted_index].item()) * 100, 2
        ),
        "scores": scores,
        "model_epoch": active_epoch,
        "num_classes": info["num_classes"],
        "input_size": list(active_input_size),
        "notice": (
            "Research prototype only. Not a medical diagnostic tool. "
            "Model scores are not calibrated clinical probabilities."
        ),
    }


@app.get("/api/metrics")
def metrics():
    """Return real evaluation results from completed experiments."""
    return {
        "classification": [
            {
                "dataset": "ISIC 2017 (3-class)",
                "model": "Basic CNN (4-layer ConvBlock)",
                "test_accuracy": 0.5333,
                "test_macro_f1": 0.4531,
                "test_macro_auc": 0.6597,
                "val_macro_f1": 0.6292,
                "best_epoch": 10,
                "augment": False,
                "per_class_f1": {
                    "MEL": 0.263,
                    "NV": 0.667,
                    "BKL": 0.429,
                },
                "per_class_auc": {
                    "MEL": 0.4935,
                    "NV": 0.6956,
                    "BKL": 0.7899,
                },
            },
            {
                "dataset": "ISIC 2018 (7-class)",
                "model": "Basic CNN (4-layer ConvBlock)",
                "test_accuracy": 0.6188,
                "test_macro_f1": 0.4514,
                "test_macro_auc": 0.8888,
                "val_macro_f1": 0.4050,
                "best_epoch": 24,
                "augment": False,
                "per_class_f1": {
                    "MEL": 0.373,
                    "NV": 0.713,
                    "BCC": 0.453,
                    "AKIEC": 0.331,
                    "BKL": 0.378,
                    "DF": 0.191,
                    "VASC": 0.702,
                },
                "per_class_auc": {
                    "MEL": 0.8204,
                    "NV": 0.8812,
                    "BCC": 0.9322,
                    "AKIEC": 0.9222,
                    "BKL": 0.7918,
                    "DF": 0.8759,
                    "VASC": 0.9979,
                },
            },
        ],
        "segmentation": {
            "model": "MALUNet",
            "isic2018_test": {
                "dice": 0.8806,
                "iou": 0.7866,
                "pixel_accuracy": 0.9397,
                "sensitivity": 0.9131,
                "specificity": 0.9483,
            },
            "isic2017_val": {
                "dice": 0.8424,
                "iou": 0.7276,
                "pixel_accuracy": 0.9459,
            },
        },
        "fusion": {
            "dataset": "ISIC 2017 test (600 images)",
            "model": "MB-DCNN (Xception)",
            "rgb_only": {
                "test_accuracy": 0.7967,
                "test_macro_f1": 0.7241,
                "mel_recall": "60/117",
            },
            "rgb_plus_mask": {
                "test_accuracy": 0.8017,
                "test_macro_f1": 0.7153,
                "mel_recall": "49/117",
            },
            "conclusion": (
                "Mask-guided fusion did not improve Macro-F1 (72.41% -> 71.53%) "
                "and reduced melanoma recall. Simple channel concatenation does not "
                "effectively leverage weak boundary information."
            ),
        },
    }


@app.post("/api/segment")
async def segment(file: UploadFile = File(...)):
    """Generate a binary lesion mask and a red overlay using MALUNet."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file.",
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image is too large. Maximum size is 10 MB.",
        )

    image = read_uploaded_image(content)
    active_model = get_segmentation_model()

    try:
        result = segment_image(active_model, image)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Segmentation failed: {exc}",
        ) from exc

    return {
        "filename": os.path.basename(
            file.filename or "uploaded_image"
        ),
        "message": "Segmentation completed.",
        **result,
        "notice": (
            "Research prototype only. The predicted mask may be inaccurate "
            "and must not be used as a medical diagnosis."
        ),
    }
