import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import os

class MK64Dataset(Dataset):
    def __init__(self, img_dir, csv_file, transform=None):
        self.img_dir = img_dir
        self.inputs_df = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.inputs_df)

    def __getitem__(self, idx):
        row = self.inputs_df.iloc[idx]
        img_path = os.path.join(self.img_dir, f"frame_{row['frame']:06d}.png")
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)
        
        # Controller inputs as float tensor
        inputs = torch.tensor([
            row['A'], row['B'], row['Z'], row['Start'],
            row['L'], row['R'], row['Up'], row['Down'], row['Left'], row['Right']
        ], dtype=torch.float32)
        
        return image, inputs
