import os
import cv2
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# Reuse ImageFolderAlbumentations from test.py (or move it into a shared module)
from test import ImageFolderAlbumentations

WEIGHTS_PATH = "vgg16_headpose_5classes.pth"
TEST_DIR = r"C:\Users\chris\fypProject\HeadPoseImageDatabase\testing"
CLASS_NAMES = ["down", "left", "right", "straight", "up"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_transform = A.Compose([
        A.LongestMaxSize(max_size=224),
        A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    test_dataset = ImageFolderAlbumentations(
        root_dir=TEST_DIR,
        transform=val_transform,
        class_to_idx=CLASS_TO_IDX,
        balance_classes=False,
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    model = models.vgg16_bn(weights=None)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, len(CLASS_NAMES))
    state_dict = torch.load(WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))

    print(f"Test Accuracy:     {acc * 100:.2f}%")
    print(f"Macro F1:          {f1_macro:.4f}")
    print(f"Weighted F1:       {f1_weighted:.4f}")
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(cm)
    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()