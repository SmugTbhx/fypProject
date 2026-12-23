import numpy as np
import cv2
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from collections import Counter
import random
import torchvision.models as models

TARGET_CLASSES = ["up", "down", "left", "right", "straight"]

class ImageFolderAlbumentations(Dataset):
    def __init__(self, root_dir, transform=None, extra_transform=None, class_transforms=None, class_extra_transforms=None, class_to_idx=None, balance_classes=False):
        self.root_dir = root_dir
        self.transform = transform
        self.extra_transform = extra_transform if extra_transform is not None else transform
        self.class_transforms = class_transforms or {}
        self.class_extra_transforms = class_extra_transforms or {}
        self.image_paths = []
        self.labels = []
        self.use_extra_flags = []

        # Find all valid subdirectories (class folders)
        entries = sorted(os.listdir(root_dir))
        subdirs = [e for e in entries if os.path.isdir(os.path.join(root_dir, e))]

        if len(subdirs) > 0:
            # Structure 1: root_dir contains class subfolders (e.g., pose_1, pose_2)
            self.classes = subdirs
            if class_to_idx is None:
                self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
            else: 
                self.class_to_idx = class_to_idx

            self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
            per_class_items = {idx: [] for idx in range(len(self.classes))}

            for cls_name in self.classes:
                class_dir = os.path.join(root_dir, cls_name)
                cls_idx = self.class_to_idx[cls_name]
                for img_name in sorted(os.listdir(class_dir)):
                    if img_name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                        img_path = os.path.join(class_dir, img_name)
                        self.image_paths.append(img_path)
                        self.labels.append(cls_idx)
                        self.use_extra_flags.append(False)
                        per_class_items[cls_idx].append(img_path)

            if balance_classes:
                max_count = max(len(items) for items in per_class_items.values())
                rng = random.Random(42)

                for cls_idx, items in per_class_items.items():
                    current_count = len(items)
                    deficit = max_count - current_count
                    if deficit > 0 and current_count > 0:
                        for i in range(deficit):
                            src_path = items[i % current_count]
                            # Optional slight shuffle after full pass
                            if i > 0 and i % current_count == 0:
                                rng.shuffle(items)
                            self.image_paths.append(src_path)
                            self.labels.append(cls_idx)
                            self.use_extra_flags.append(True)

        else:
            raise ValueError(
                f"Expected class subfolders inside '{root_dir}', but found none. "
                "Make sure 'distracted', 'somewhatfocused', and 'focused' exist inside each split folder."
            )

        # Print debug status
        counts = Counter(self.labels)
        count_summary = {cls_name: counts[idx] for cls_name, idx in self.class_to_idx.items()}
        print(f"Loaded {len(self.image_paths)} total samples from: {root_dir}")
        print(f"Samples per class: {count_summary}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)

        if image is None:
            raise FileNotFoundError(f"Could not read image at path: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = self.labels[idx]
        cls_name = self.idx_to_class[label]

        if self.use_extra_flags[idx]:
            active_transform = self.class_extra_transforms.get(cls_name, self.extra_transform)
        else:
            active_transform = self.class_transforms.get(cls_name, self.transform)

        if active_transform:
            augmented = active_transform(image=image)
            image = augmented["image"]

        return image, label
    
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = (correct / total) * 100 if total > 0 else 0.0
    return avg_loss, accuracy

# Necessary for Windows multiprocessing with num_workers > 0
if __name__ == '__main__':

    base_dir = r"C:\Users\chris\fypProject\HeadPoseImageDatabase"
    train_dir = os.path.join(base_dir, "training")
    val_dir = os.path.join(base_dir, "validation")
    test_dir = os.path.join(base_dir, "testing")

    train_transform = A.Compose([
        A.LongestMaxSize(max_size=224),
        A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.Rotate(limit=5, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    extra_train_transform = A.Compose([
        A.LongestMaxSize(max_size=224),
        A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-5, 5), p=0.8),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.8),
        A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    straight_transform = A.Compose([
        A.LongestMaxSize(max_size=224),
        A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.Rotate(limit=4, p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    straight_extra_transform = A.Compose([
        A.LongestMaxSize(max_size=224),
        A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.Rotate(limit=5, p=0.4),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    val_transform = A.Compose([
        A.LongestMaxSize(max_size=224),
        A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    class_transforms = {"straight": straight_transform}
    class_extra_transforms = {"straight": straight_extra_transform}

    train_dataset = ImageFolderAlbumentations(
        root_dir=train_dir, 
        transform=train_transform,
        extra_transform=extra_train_transform,
        class_transforms=class_transforms,  
        class_extra_transforms=class_extra_transforms,
        balance_classes=False
    )

    # --- Save sample 224x224 transformed images for visual inspection ---
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    os.makedirs("debug_transforms", exist_ok=True)
    for idx in range(min(8, len(train_dataset))):
        img_tensor, lbl = train_dataset[idx]
        cls_name = train_dataset.idx_to_class[lbl]
        vis = (img_tensor.numpy() * std + mean).clip(0.0, 1.0)
        vis_bgr = cv2.cvtColor((vis.transpose(1, 2, 0) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"debug_transforms/sample_{idx}_{cls_name}.jpg", vis_bgr)

    print("Saved debug images to 'debug_transforms/'. Exiting before training.")
    #exit()

    val_dataset = ImageFolderAlbumentations(
        root_dir=val_dir, 
        transform=val_transform,
        class_to_idx=train_dataset.class_to_idx  # Ensure consistent class mapping
    )

    test_dataset = ImageFolderAlbumentations(
        root_dir=test_dir,
        transform=val_transform,
        class_to_idx=train_dataset.class_to_idx,
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

    # Verify batch extraction
    images, labels = next(iter(train_loader))
    print("Batch Image Shape:", images.shape)
    print("Batch Labels Shape:", labels.shape)

    # ---------------------------------------------------------
    # 1. Setup Device (GPU if available, otherwise CPU)
    # ---------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # ---------------------------------------------------------
    # 2. Adjust VGG16 Output Layer for Your Dataset
    # ---------------------------------------------------------
    # Assuming 15 subjects / classes in your head pose database
    num_classes = len(train_dataset.classes)  # Dynamically get number of classes  
    
    model = models.vgg16_bn(weights="DEFAULT")  # Load VGG16 with batch normalization and pretrained weights
    print("VGG16 loaded successfully!") 
    
    # Replace the default 1000-class output layer with your class count
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    
    # Send the model to GPU or CPU
    model = model.to(device)

    # ---------------------------------------------------------
    # 3. Define Loss Function & Optimizer
    # ---------------------------------------------------------
    criterion = nn.CrossEntropyLoss()
    
    # Learning rate is set slightly higher (1e-3 or 1e-4) when training from scratch
    optimizer = optim.Adam(model.parameters(), lr=0.00001)

    # ---------------------------------------------------------
    # 4. The Training & Validation Loop
    # ---------------------------------------------------------
    epochs = 15

    for epoch in range(epochs):
        # --- TRAINING PHASE ---
        model.train()  # Set model to training mode (enables Dropout & Batch Normalization)
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            # Move batch tensors to GPU / CPU
            images, labels = images.to(device), labels.to(device)

            # A. Clear past gradients from previous step
            optimizer.zero_grad()

            # B. Forward Pass: Pass batch through VGG16
            outputs = model(images)

            # C. Calculate Loss
            loss = criterion(outputs, labels)

            # D. Backward Pass: Compute gradients via backpropagation
            loss.backward()

            # E. Update Weights: Optimizer takes a step
            optimizer.step()

            # Track statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        epoch_train_loss = running_loss / total_train
        epoch_train_acc = (correct_train / total_train) * 100

        epoch_val_loss, epoch_val_acc = evaluate(model, val_loader, criterion, device)

        # Print progress per epoch
        print(f"Epoch [{epoch+1}/{epochs}] "
              f"| Train Loss: {epoch_train_loss:.4f} - Train Acc: {epoch_train_acc:.2f}% "
              f"| Val Loss: {epoch_val_loss:.4f} - Val Acc: {epoch_val_acc:.2f}%")

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nFinal Test Results -> Loss: {test_loss:.4f} | Accuracy: {test_acc:.2f}%")

    torch.save(model.state_dict(), "vgg16_headpose_5classes.pth")
    print("Model training complete and weights saved to 'vgg16_headpose_5classes.pth'!")