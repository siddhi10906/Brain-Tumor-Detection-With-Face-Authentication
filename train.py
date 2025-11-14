
#step 1: connect to Drive
import os
DATASET_PATH = "/content/drive/MyDrive/mri_dataset"  
#step 1:path
TRAIN_PATH = os.path.join(DATASET_PATH, "training")
VAL_PATH   = os.path.join(DATASET_PATH, "testing")

# Step 3: Imports

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader


# Step 4: Classes & Device
CLASS_NAMES = ["glioma","meningioma","notumor","pituitary"]
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Step 5: Data Augmentation

train_transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

# Step 6: Datasets & DataLoaders

train_dataset = datasets.ImageFolder(TRAIN_PATH, transform=train_transforms)
val_dataset   = datasets.ImageFolder(VAL_PATH, transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=16, shuffle=False)

print(f"Number of training images: {len(train_dataset)}")
print(f"Number of validation images: {len(val_dataset)}")

# Step 7: Model Setup
model = models.densenet121(weights=None)
in_features = model.classifier.in_features
model.classifier = nn.Linear(in_features, len(CLASS_NAMES))
model = model.to(device)

# Step 8: Loss & Optimizer

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Step 9: Training Loop
epochs = 10  
best_val_acc = 0.0

for epoch in range(epochs):
    # --- Training ---
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    train_acc = 100 * correct / total
    train_loss = running_loss / len(train_loader)


    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
    val_acc = 100 * val_correct / val_total

    print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        os.makedirs("/content/drive/MyDrive/brain_model", exist_ok=True)
        torch.save(model.state_dict(), "/content/drive/MyDrive/brain_model/mri_classifier.pth")
        print(f" New best model saved with Val Acc: {best_val_acc:.2f}%")

print(" Training Complete!")
