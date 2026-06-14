import torch
from start_mk_ai import MK64Model  # or wherever your model class is defined

# Initialize the same architecture
model = MK64Model(input_shape=(3, 224, 224))
model.load_state_dict(torch.load("C:\\Users\\Alex\\mk64_model.pth", map_location="cuda" if torch.cuda.is_available() else "cpu"))
model.eval()  # set to inference mode