"""Fine-tunes ResNet18 on GLACIER vs NOT_GLACIER, logs to MLflow, then
generates Grad-CAM heatmaps for every glacier image."""

import glob
import os
from pathlib import Path

import mlflow

from pipeline.resnet_model import train, load_trained_model, GLACIER_DIRS, GLACIER_FILENAME_PREFIX, MODEL_PATH
from pipeline.gradcam import generate_heatmap

PROJECT_ROOT = Path(__file__).resolve().parent
HEATMAP_DIR = PROJECT_ROOT / "results" / "heatmaps"

EPOCHS = 10
BATCH_SIZE = 8
LR = 1e-4


def main():
    # sqlite, not the plain filesystem store (deprecated in newer MLflow) or
    # a file: URI (mis-parses the space in "glacier project").
    mlflow.set_tracking_uri("sqlite:///" + str(PROJECT_ROOT / "mlflow.db"))
    mlflow.set_experiment("glacier_resnet18_classification")

    with mlflow.start_run():
        mlflow.log_params({
            "model": "resnet18",
            "pretrained": "imagenet",
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "optimizer": "adam",
            "loss": "cross_entropy",
        })

        model, history = train(epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR)

        for entry in history:
            mlflow.log_metrics(
                {"train_loss": entry["train_loss"], "val_acc": entry["val_acc"], "val_f1": entry["val_f1"]},
                step=entry["epoch"],
            )

        mlflow.log_artifact(str(MODEL_PATH))

    print("\nGenerating Grad-CAM heatmaps for glacier images...")
    model = load_trained_model()
    for d in GLACIER_DIRS:
        for image_path in sorted(glob.glob(str(d / f"{GLACIER_FILENAME_PREFIX}*.jpg"))):
            fname = os.path.basename(image_path)
            stem = os.path.splitext(fname)[0]  # e.g. "gangotri_2010_OCT" - keeps locations from colliding
            out_path = HEATMAP_DIR / f"{stem}_heatmap.jpg"
            result = generate_heatmap(model, image_path, out_path=out_path)
            label = "GLACIER" if result["predicted_class_idx"] == 1 else "NOT_GLACIER"
            print(f"  {fname:<32} -> predicted={label:<12} confidence={result['confidence']:.3f}  saved={out_path.name}")


if __name__ == "__main__":
    main()
