import cv2
import os

input_folder = "D:/Alex/random/N64/AI/frames"
output_folder = "D:/Alex/random/N64/AI/frames/downsampled/"
os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if filename.endswith(".png"):
        img = cv2.imread(os.path.join(input_folder, filename))
        resized = cv2.resize(img, (224, 224))
        cv2.imwrite(os.path.join(output_folder, filename), resized)