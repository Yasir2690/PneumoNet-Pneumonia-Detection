# Test PneumoNet on chest X-rays
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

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

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = PneumoNet(num_classes=2).to(device)
model.load_state_dict(torch.load('weights/pneumonet_best.pth', map_location=device))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Test on validation images
test_dir = 'chest_xray/val'
classes = ['NORMAL', 'PNEUMONIA']

print("="*50)
print("🔥 PNEUMONET - TEST RESULTS")
print("="*50)

correct = 0
total = 0

for class_name in classes:
    class_path = os.path.join(test_dir, class_name)
    if os.path.exists(class_path):
        print(f"\n📂 Testing {class_name} images:")
        for img_name in os.listdir(class_path):
            # Skip system files
            if img_name.startswith('.') or img_name == '.DS_Store':
                continue
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
                
            img_path = os.path.join(class_path, img_name)
            try:
                image = Image.open(img_path).convert('RGB')
                input_tensor = transform(image).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    output = model(input_tensor)
                    probs = torch.nn.functional.softmax(output[0], dim=0)
                    pred_class = torch.argmax(probs).item()
                    confidence = probs[pred_class].item()
                
                total += 1
                if classes[pred_class] == class_name:
                    correct += 1
                    print(f"   ✅ {img_name[:30]}... -> {classes[pred_class]} ({confidence:.1%})")
                else:
                    print(f"   ❌ {img_name[:30]}... -> {classes[pred_class]} ({confidence:.1%})")
            except Exception as e:
                print(f"   ⚠️ Skipping {img_name}: {e}")

print("\n" + "="*50)
print(f"📊 OVERALL ACCURACY: {correct}/{total} = {100*correct/total:.1f}%")
print("="*50)