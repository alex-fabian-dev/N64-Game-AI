import os
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torch.optim as optim
from sklearn.model_selection import train_test_split

# === CONFIG ===
base_dir = Path(r"D:\Alex\random\N64\N64\Screenshots")
good_dir = base_dir / "good_menu_states"
bad_dir = base_dir / "bad_menu_states"
save_path = base_dir / "menu_state_model.pth"

# === Dataset class ===
class MenuDataset(Dataset):
    def __init__(self, good_dir, bad_dir, transform=None):
        self.samples = []
        for f in good_dir.glob("*.*"):
            if f.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                self.samples.append((f, 1))
        for f in bad_dir.glob("*.*"):
            if f.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                self.samples.append((f, 0))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)

# === Transforms ===
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
])

# === Dataset & split ===
dataset = MenuDataset(good_dir, bad_dir, transform)
train_idx, val_idx = train_test_split(list(range(len(dataset))), test_size=0.2, random_state=42)
train_ds = torch.utils.data.Subset(dataset, train_idx)
val_ds = torch.utils.data.Subset(dataset, val_idx)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

# === Model definition ===
class MenuClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# === Training setup ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MenuClassifier().to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# === Training loop ===
for epoch in range(10):  # adjust epochs if you like
    model.train()
    train_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
        optimizer.zero_grad()
        preds = model(imgs)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * imgs.size(0)
    train_loss /= len(train_loader.dataset)

    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
            preds = model(imgs)
            predicted = (preds > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    acc = correct / total
    print(f"Epoch {epoch+1}/10 - Loss: {train_loss:.4f} - Val Acc: {acc:.3f}")

# === Save model ===
torch.save(model.state_dict(), save_path)
print(f"✅ Model saved to {save_path}")
