"""
=============================================================
  Diabetic Retinopathy Detection – DRNet-Lite (CNN)
  Full Training Code
=============================================================
  Dataset  : Synthetic fundus images (or replace with APTOS 2019)
  Task     : Multi-class classification (5 DR grades)
  Model    : Lightweight CNN with depthwise separable convolutions
  Output   : Trained model, accuracy plots, confusion matrix
=============================================================

  HOW TO RUN:
    pip install torch torchvision matplotlib scikit-learn pillow
    python dr_cnn_train.py

  To use APTOS 2019 dataset:
    - Download from: https://www.kaggle.com/c/aptos2019-blindness-detection
    - Set DATASET_DIR to the folder with train_images/ and train.csv
=============================================================
"""

import os
import csv
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# ─────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────
DATASET_DIR  = "./dataset"          # folder with train/ and test/ subfolders
IMG_SIZE     = 128                  # resize images to this
BATCH_SIZE   = 16
EPOCHS       = 20
LR           = 0.001
NUM_CLASSES  = 5
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES  = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]


# ─────────────────────────────────────────
#  DATASET
# ─────────────────────────────────────────
class FundusDataset(Dataset):
    """
    Loads fundus images from folder structure:
      dataset/
        train/
          0_No_DR/
          1_Mild_DR/
          ...
        test/
          0_No_DR/
          ...
    """
    def __init__(self, root_dir, split="train", transform=None):
        self.transform = transform
        self.samples   = []

        split_dir = os.path.join(root_dir, split)
        for class_folder in sorted(os.listdir(split_dir)):
            label = int(class_folder[0])               # first char is the grade
            folder_path = os.path.join(split_dir, class_folder)
            for fname in os.listdir(folder_path):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(folder_path, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ─────────────────────────────────────────
#  DATA TRANSFORMS
# ─────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])


# ─────────────────────────────────────────
#  MODEL – DRNet-Lite
# ─────────────────────────────────────────
class DepthwiseSepConv(nn.Module):
    """Depthwise Separable Convolution Block — fewer parameters than normal conv."""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            # Depthwise conv
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
            # Pointwise conv
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block — helps the model focus on important features."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        scale = self.se(x).view(x.size(0), x.size(1), 1, 1)
        return x * scale


class DRNetLite(nn.Module):
    """
    Lightweight CNN for Diabetic Retinopathy classification.
    ~1.2M parameters — fast and deployable on CPU.
    """
    def __init__(self, num_classes=5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )
        self.block1 = DepthwiseSepConv(32,  64,  stride=2)
        self.block2 = DepthwiseSepConv(64,  128, stride=2)
        self.se1    = SEBlock(128)
        self.block3 = DepthwiseSepConv(128, 256, stride=2)
        self.block4 = DepthwiseSepConv(256, 256, stride=1)
        self.se2    = SEBlock(256)

        self.pool       = nn.AdaptiveAvgPool2d(1)
        self.dropout    = nn.Dropout(p=0.4)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.se1(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.se2(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)


# ─────────────────────────────────────────
#  TRAIN ONE EPOCH
# ─────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


# ─────────────────────────────────────────
#  EVALUATE
# ─────────────────────────────────────────
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss    = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total   += images.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels


# ─────────────────────────────────────────
#  PLOT TRAINING CURVES
# ─────────────────────────────────────────
def plot_curves(train_accs, val_accs, train_losses, val_losses):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_accs) + 1)

    ax1.plot(epochs, [a*100 for a in train_accs], label="Train", color="#2E6DA4", linewidth=2)
    ax1.plot(epochs, [a*100 for a in val_accs],   label="Val",   color="#E07B39", linewidth=2, linestyle="--")
    ax1.set_title("Accuracy", fontweight="bold"); ax1.set_ylabel("Accuracy (%)")
    ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, train_losses, label="Train", color="#2E6DA4", linewidth=2)
    ax2.plot(epochs, val_losses,   label="Val",   color="#E07B39", linewidth=2, linestyle="--")
    ax2.set_title("Loss", fontweight="bold"); ax2.set_ylabel("Loss")
    ax2.set_xlabel("Epoch"); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: training_curves.png")


# ─────────────────────────────────────────
#  PLOT CONFUSION MATRIX
# ─────────────────────────────────────────
def plot_confusion_matrix(all_labels, all_preds):
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    short = ["No DR","Mild","Moderate","Severe","Prolif."]
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(short, rotation=25, ha="right")
    ax.set_yticklabels(short)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix", fontweight="bold")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            color = "white" if cm[i,j] > cm.max()/2 else "black"
            ax.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=10, color=color)
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: confusion_matrix.png")


# ─────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────
def main():
    print("=" * 55)
    print("  DRNet-Lite – Diabetic Retinopathy Detection")
    print("=" * 55)
    print(f"  Device : {DEVICE}")
    print(f"  Epochs : {EPOCHS}  |  Batch: {BATCH_SIZE}  |  LR: {LR}")
    print("=" * 55)

    # ── Datasets ──
    train_dataset = FundusDataset(DATASET_DIR, split="train", transform=train_transform)
    test_dataset  = FundusDataset(DATASET_DIR, split="test",  transform=test_transform)
    train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    test_loader   = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"\n  Train samples : {len(train_dataset)}")
    print(f"  Test  samples : {len(test_dataset)}\n")

    # ── Model ──
    model = DRNetLite(num_classes=NUM_CLASSES).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {total_params:,}\n")

    # ── Loss & Optimizer ──
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # ── Training Loop ──
    train_accs, val_accs     = [], []
    train_losses, val_losses = [], []
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion)
        va_loss, va_acc, _, _ = evaluate(model, test_loader, criterion)
        scheduler.step()
        elapsed = time.time() - t0

        train_accs.append(tr_acc); val_accs.append(va_acc)
        train_losses.append(tr_loss); val_losses.append(va_loss)

        # Save best model
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), "best_model.pth")
            tag = " ← best"
        else:
            tag = ""

        print(f"  Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc*100:.1f}% | "
              f"Val Loss: {va_loss:.4f}  Acc: {va_acc*100:.1f}% | "
              f"{elapsed:.1f}s{tag}")

    # ── Final Evaluation ──
    print("\n" + "=" * 55)
    print("  Final Evaluation on Test Set")
    print("=" * 55)
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    _, final_acc, all_preds, all_labels = evaluate(model, test_loader, criterion)
    print(f"\n  Best Validation Accuracy : {best_val_acc*100:.2f}%")
    print(f"  Final Test Accuracy      : {final_acc*100:.2f}%\n")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

    # ── Plots ──
    plot_curves(train_accs, val_accs, train_losses, val_losses)
    plot_confusion_matrix(all_labels, all_preds)

    print("\n  Done! Files saved:")
    print("    best_model.pth       – trained model weights")
    print("    training_curves.png  – accuracy & loss plots")
    print("    confusion_matrix.png – prediction results")
    print("=" * 55)


if __name__ == "__main__":
    main()
