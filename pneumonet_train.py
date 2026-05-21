# PneumoNet - Pneumonia Detection from Chest X-rays
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import os

# Configuration
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("="*60)
print("🔥 PNEUMONET - PNEUMONIA DETECTION")
print("="*60)
print(f"📊 Device: {DEVICE}")
print(f"📊 Epochs: {EPOCHS}")
print(f"📊 Batch Size: {BATCH_SIZE}")

# Data transforms
transform_train = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

transform_val = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load dataset
print("\n📦 Loading dataset...")

train_dataset = datasets.ImageFolder('chest_xray/train', transform=transform_train)
val_dataset = datasets.ImageFolder('chest_xray/val', transform=transform_val)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"✅ Classes: {train_dataset.classes}")
print(f"✅ Train images: {len(train_dataset)}")
print(f"✅ Val images: {len(val_dataset)}")

# Simple but effective CNN for pneumonia detection
class PneumoNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 16 * 16, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(-1, 128 * 16 * 16)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model = PneumoNet(num_classes=2).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

print("\n🚀 Starting training...")
print("-" * 50)

best_val_acc = 0

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    train_acc = 100 * correct / total
    
    # Validation
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    
    val_acc = 100 * val_correct / val_total
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        os.makedirs('weights', exist_ok=True)
        torch.save(model.state_dict(), 'weights/pneumonet_best.pth')
        print(f"💾 New best model! Val Acc: {val_acc:.2f}%")
    
    print(f"Epoch {epoch+1:2d}/{EPOCHS} - Loss: {running_loss:.4f} - Train Acc: {train_acc:.2f}% - Val Acc: {val_acc:.2f}%")

print("\n" + "="*50)
print(f"✅ PneumoNet Training Complete!")
print(f"📁 Best model: weights/pneumonet_best.pth")
print(f"📊 Best Validation Accuracy: {best_val_acc:.2f}%")