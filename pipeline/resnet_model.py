"""ResNet18 fine-tuning for GLACIER vs NOT_GLACIER classification."""

import glob
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models
from sklearn.metrics import accuracy_score, f1_score

from pipeline.preprocess import load_and_convert, RESNET_TRANSFORM

PROJECT_ROOT = Path(__file__).resolve().parent.parent

GLACIER_DIRS = [PROJECT_ROOT / "images"]
NOT_GLACIER_DIRS = [PROJECT_ROOT / "sea level images"]

# Gangotri only for now - other glaciers in images/ (peritomoreno_*) are
# excluded until we get to them.
GLACIER_FILENAME_PREFIX = "gangotri_"

CLASS_NAMES = ["NOT_GLACIER", "GLACIER"]
MODEL_PATH = PROJECT_ROOT / "models" / "resnet18_glacier.pt"


def collect_labeled_images():
    samples = []
    for d in GLACIER_DIRS:
        for path in sorted(glob.glob(str(d / f"{GLACIER_FILENAME_PREFIX}*.jpg"))):
            samples.append((path, 1))
    for d in NOT_GLACIER_DIRS:
        for path in sorted(glob.glob(str(d / "*.jpg"))):
            samples.append((path, 0))
    return samples


class GlacierDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = load_and_convert(path)
        tensor = RESNET_TRANSFORM(img)
        return tensor, label


def split_samples(samples, val_fraction=0.2, seed=42):
    by_class = {0: [], 1: []}
    for s in samples:
        by_class[s[1]].append(s)

    rng = random.Random(seed)
    train, val = [], []
    for label, group in by_class.items():
        rng.shuffle(group)
        n_val = max(1, int(len(group) * val_fraction))
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def make_weighted_sampler(samples):
    labels = [label for _, label in samples]
    class_counts = {c: labels.count(c) for c in set(labels)}
    weights = [1.0 / class_counts[label] for label in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, f1


def train(epochs=10, batch_size=8, lr=1e-4, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    samples = collect_labeled_images()
    if not samples:
        raise RuntimeError("No training images found in images/ or 'sea level images/'.")

    train_samples, val_samples = split_samples(samples)
    train_ds = GlacierDataset(train_samples)
    val_ds = GlacierDataset(val_samples)

    sampler = make_weighted_sampler(train_samples)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_ds)
        val_acc, val_f1 = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc, "val_f1": val_f1})
        print(f"Epoch {epoch:2d}/{epochs} - loss: {train_loss:.4f}  val_acc: {val_acc:.3f}  val_f1: {val_f1:.3f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    return model, history


def load_trained_model(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model
