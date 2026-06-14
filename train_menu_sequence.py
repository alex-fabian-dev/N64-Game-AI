import os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ------------------------
# Configuration
# ------------------------
DATA_DIR = r"D:\\Alex\\random\\N64\\N64\\Screenshots\\good_menu_states"
MODEL_PATH = r"D:\\Alex\\random\\N64\\AI\\menu_sequence_model.pth"
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 0.001
INPUT_SIZE = (64, 64)  # resize screenshots
BUTTON_ORDER = ["P1 A", "P1 B", "P1 Z", "P1 Start", "P1 L", "P1 R",
                "P1 DPad U", "P1 DPad D", "P1 DPad L", "P1 DPad R"]

# ------------------------
# Map images to button vectors
# ------------------------
image_to_buttons = {
    # 150cc selection
    "select_cup_sequence_1.png": [1,0,0,0,0,0,0,0,0,0],  # A
    "select_cup_sequence_2.png": [1,0,0,0,0,0,0,0,0,0],  # A
    "select_cup_sequence_3.png": [0,0,0,0,0,0,0,1,0,0],  # Down
    "select_cup_sequence_4.png": [0,0,0,0,0,0,0,1,0,0],  # Down
    "select_cup_sequence_5.png": [1,0,0,0,0,0,0,0,0,0],  # A
    "select_cup_sequence_6.png": [1,0,0,0,0,0,0,0,0,0],  # A
    # Toad selection
    "player_select_sequence_start.png": [0,0,0,0,0,0,0,0,0,0],  # wait
    "toad_1.png": [0,0,0,0,0,0,0,0,0,1],  # Right
    "toad_2.png": [0,0,0,0,0,0,0,0,0,1],  # Right
    "toad_3.png": [0,0,0,0,0,0,0,0,0,1],  # Right
    "toad_4.png": [1,0,0,0,0,0,0,0,0,0],  # A
    "toad_5.png": [1,0,0,0,0,0,0,0,0,0],  # A
    # Mushroom Cup
    "start_cup_selection_process.png": [0,0,0,0,0,0,0,0,0,0],  # wait
    "mushroom_1.png": [1,0,0,0,0,0,0,0,0,0],  # A
    "mushroom_2.png": [1,0,0,0,0,0,0,0,0,0],  # A
}

# ------------------------
# Dataset
# ------------------------
class MenuDataset(Dataset):
    def __init__(self, data_dir, image_map, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        for img_name, buttons in image_map.items():
            img_path = os.path.join(data_dir, img_name)
            if os.path.exists(img_path):
                self.samples.append((img_path, torch.tensor(buttons, dtype=torch.float32)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, buttons = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, buttons

# ------------------------
# Transform
# ------------------------
transform = transforms.Compose([
    transforms.Resize(INPUT_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
])

# ------------------------
# CNN Model
# ------------------------
class MenuCNN(nn.Module):
    def __init__(self, num_outputs=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, stride=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=2)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2)
        self.flatten_size = self._get_flatten_size()
        self.fc1 = nn.Linear(self.flatten_size, 128)
        self.fc2 = nn.Linear(128, num_outputs)

    def _get_flatten_size(self):
        with torch.no_grad():
            x = torch.zeros(1,3,*INPUT_SIZE)
            x = F.relu(self.conv1(x))
            x = F.relu(self.conv2(x))
            x = F.relu(self.conv3(x))
            return x.numel()

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = torch.flatten(x,1)
        x = F.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))  # sigmoid for multi-label button presses
        return x

# ------------------------
# Training
# ------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = MenuDataset(DATA_DIR, image_to_buttons, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = MenuCNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.BCELoss()  # binary cross-entropy for multi-button prediction

for epoch in range(EPOCHS):
    total_loss = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(loader):.4f}")

# ------------------------
# Save model
# ------------------------
torch.save(model.state_dict(), MODEL_PATH)
print(f"✅ Menu sequence model saved to {MODEL_PATH}")
