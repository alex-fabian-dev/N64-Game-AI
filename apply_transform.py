from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),  # optional, already downsampled
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
])

dataset = MK64Dataset("D:/Alex/random/N64/AI/frames/downsampled", "D:/Alex/random/N64/AI/MK64Inputs.csv", transform=transform)
