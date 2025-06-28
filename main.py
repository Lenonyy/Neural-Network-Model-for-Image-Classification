import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os

# 🖼️ 1. Veri Hazırlığı
data_dir = 'veri'
train_path = os.path.join(data_dir, 'egitim')
test_path = os.path.join(data_dir, 'test')

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder(train_path, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

test_dataset = datasets.ImageFolder(test_path, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

class_names = train_dataset.classes
num_classes = len(class_names)
print(f"Sınıflar: {class_names}")

# 🧠 2. Transfer Learning (ResNet18)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# 🔧 3. Eğitim
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)
epochs = 5
train_losses = []

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

# 📊 4. Test
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

accuracy = 100 * correct / total
print(f"Test Doğruluğu: %{accuracy:.2f}")

# 📈 5. Eğitim Kaybı Grafiği
plt.plot(train_losses, label='Eğitim Kaybı')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Eğitim Kaybı Grafiği')
plt.legend()
plt.show()

# 💾 6. Modeli Kaydet
torch.save(model.state_dict(), 'egitilmis_model.pth')
print("Model kaydedildi.")

# 🎯 7. Tahminleri Görselleştir
from tahmin_gorsellestirme import gorselleri_goster_ve_tahmin_et
gorselleri_goster_ve_tahmin_et(model, test_loader, class_names, device, num_images=6)