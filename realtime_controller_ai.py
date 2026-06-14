import socket
import io
import signal
import sys
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

# ================= CONFIG =================
HOST = "127.0.0.1"
PORT = 9999
MENU_MODEL_PATH = r"D:\Alex\random\N64\AI\menu_sequence_model.pth"
MOVE_MODEL_PATH = r"D:\Alex\random\N64\AI\move_sequencer_model.pth"  # example

# ================= CTRL+C =================
def signal_handler(sig, frame):
    print("\n🛑 Ctrl+C pressed. Exiting cleanly...")
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

# ================= MODELS =================
class MenuStateModel(nn.Module):
    def __init__(self, num_outputs=10, input_size=(64,64)):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 5, stride=2)
        self.conv2 = nn.Conv2d(16, 32, 5, stride=2)
        self.conv3 = nn.Conv2d(32, 64, 3, stride=2)

        # calculate flatten size dynamically
        self.flatten_size = self._get_flatten_size(input_size)
        self.fc1 = nn.Linear(self.flatten_size, 128)
        self.fc2 = nn.Linear(128, num_outputs)

    def _get_flatten_size(self, input_size):
        with torch.no_grad():
            x = torch.zeros(1, 3, *input_size)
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
        return torch.sigmoid(self.fc2(x))  # sigmoid for multi-button prediction

class MoveSequencerModel(nn.Module):
    def __init__(self, num_outputs=10):
        super().__init__()
        # Simplified example; replace with your actual MoveSequencer arch
        self.lstm = nn.LSTM(input_size=64*64*3, hidden_size=128, num_layers=2, batch_first=True)
        self.fc = nn.Linear(128, num_outputs)

    def forward(self, x):
        # Flatten frame
        x = x.view(x.size(0), 1, -1)
        out, _ = self.lstm(x)
        return torch.sigmoid(self.fc(out[:, -1, :]))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Menu model
menu_model = MenuStateModel()
menu_model.load_state_dict(torch.load(MENU_MODEL_PATH, map_location=device, weights_only=True))
menu_model.to(device).eval()
print("✅ Menu model loaded.")

# Load Move Sequencer model
move_model = MoveSequencerModel()
# Replace with actual checkpoint if available
# move_model.load_state_dict(torch.load(MOVE_MODEL_PATH, map_location=device))
move_model.to(device).eval()
print("✅ Move sequencer model loaded.")

# ================= TRANSFORMS =================
menu_transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor()
])

move_transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor()
])

button_order = ["A","B","Z","Start","L","R","DPad U","DPad D","DPad L","DPad R"]

# ================= PREDICTION HELPERS =================
def predict_menu(img):
    tensor = menu_transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = torch.sigmoid(menu_model(tensor)).cpu().numpy().flatten()
    return (out > 0.5).astype(int).tolist()

def predict_move(img):
    tensor = move_transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = move_model(tensor).cpu().numpy().flatten()
    return (out > 0.5).astype(int).tolist()

# ================= SOCKET SERVER =================
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((HOST, PORT))
server.listen(1)
print(f"🛰️ Listening on {HOST}:{PORT} ...")
conn, addr = server.accept()
print(f"🔗 Connected to {addr}")

def recvall(sock, n):
    data = b""
    while len(data) < n:
        packet = sock.recv(n - len(data))
        if not packet:
            return None
        data += packet
    return data

# ================= MAIN LOOP =================
in_menu = True  # flag to switch models

while True:
    try:
        conn.sendall(b"READY\n")
        while True:
            # --- Receive header ---
            header = b""
            while not header.endswith(b"\n"):
                chunk = conn.recv(1)
                if not chunk:
                    raise ConnectionError("Connection closed")
                header += chunk

            if header.startswith(b"IMG\n"):
                # --- Receive image ---
                size_line = b""
                while not size_line.endswith(b"\n"):
                    size_line += conn.recv(1)
                img_size = int(size_line.strip())
                img_bytes = recvall(conn, img_size)
                if not img_bytes:
                    continue
                # img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                # try:
                #     img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                # except Exception as e:
                #     print("❌ Failed to open image:", e)
                #     continue

                try:
                    # Attempt to load the image from bytes
                    img = Image.open(io.BytesIO(img_bytes))
                    img.verify()  # Validate image format (raises exception if corrupt)
                    img = img.convert("RGB")  # Convert to RGB after verification
                except Exception as e:
                    print(f"❌ Received corrupted or invalid image ({len(img_bytes)} bytes):", e)
                    continue  # Skip this frame and wait for the next one

                # --- Predict ---
                if in_menu:
                    buttons = predict_menu(img)
                    # Example condition to leave menu:
                    # if 'Start' pressed and certain pattern detected
                    if buttons[button_order.index("Start")]:
                        in_menu = False
                        print("🎮 Leaving menu → Move Sequencer now active.")
                else:
                    buttons = predict_move(img)

                # --- Send back ---
                reply = ",".join(map(str, buttons)) + "\n"
                conn.sendall(reply.encode("utf-8"))
                print("🧠 Sent prediction:", reply.strip())

    except Exception as e:
        print("❌ Connection error:", e)
    finally:
        conn.close()
        print("🔒 Connection closed — waiting for next client...")
        conn, addr = server.accept()
        print(f"🔗 Reconnected to {addr}")
