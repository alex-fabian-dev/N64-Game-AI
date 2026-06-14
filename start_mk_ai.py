import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import os
from torchvision import transforms
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------
# Dataset
# ----------------------------
class MK64Dataset(Dataset):
    def __init__(self, img_dir, csv_file, transform=None):
        self.img_dir = img_dir
        self.inputs_df = pd.read_csv(csv_file, dtype={"frame": int})
        self.transform = transform

        # Keep only rows for which an image exists
        self.inputs_df = self.inputs_df[self.inputs_df["frame"].apply(
            lambda f: os.path.exists(os.path.join(img_dir, f"frame_{f:06d}.png"))
        )].reset_index(drop=True)

        print(f"✅ Loaded {len(self.inputs_df)} valid frames with images")

    def __len__(self):
        return len(self.inputs_df)

    def __getitem__(self, idx):
        row = self.inputs_df.iloc[idx]
        frame_num = int(row['frame'])
        img_path = os.path.join(self.img_dir, f"frame_{frame_num:06d}.png")
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)
        
        inputs = torch.tensor([
            row['A'], row['B'], row['Z'], row['Start'],
            row['L'], row['R'], row['Up'], row['Down'], row['Left'], row['Right']
        ], dtype=torch.float32)
        
        return image, inputs

# ----------------------------
# Transform
# ----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
])

dataset = MK64Dataset(
    "D:\\Alex\\random\\N64\\AI\\frames\\downsampled",
    "D:\\Alex\\random\\N64\\AI\\MK64Inputs.csv",
    transform=transform
)

dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# ----------------------------
# Model
# ----------------------------
class MK64Model(nn.Module):
    def __init__(self, input_shape=(3, 224, 224), num_outputs=10):
        super(MK64Model, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, stride=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=2)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2)

        # Compute flatten size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            n_flatten = self._get_flatten_size(dummy)
            print(f"Flatten size: {n_flatten}")

        self.fc1 = nn.Linear(n_flatten, 128)
        self.fc2 = nn.Linear(128, num_outputs)  # raw logits

    def _get_flatten_size(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return x.numel()

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)  # raw logits for BCEWithLogitsLoss
        return x

# ----------------------------
# Device (GPU if available)
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = MK64Model(input_shape=(3, 224, 224)).to(device)

# ----------------------------
# Optimizer and Loss
# ----------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.BCEWithLogitsLoss()  # automatically applies sigmoid

# ----------------------------
# Training loop
# ----------------------------
from tqdm import tqdm

num_epochs = 10
for epoch in range(num_epochs):
    running_loss = 0.0
    for images, targets in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
    
    avg_loss = running_loss / len(dataset)
    print(f"Epoch {epoch+1}/{num_epochs} — Average Loss: {avg_loss:.4f}")


torch.save(model.state_dict(), "mk64_model.pth")