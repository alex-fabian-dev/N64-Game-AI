import torch.nn as nn
import torch.nn.functional as F

class MK64CNN(nn.Module):
    def __init__(self):
        super(MK64CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 5, stride=2)
        self.conv2 = nn.Conv2d(16, 32, 5, stride=2)
        self.conv3 = nn.Conv2d(32, 64, 5, stride=2)
        self.fc1 = nn.Linear(64*24*24, 128)  # adjust depending on output size
        self.fc2 = nn.Linear(128, 10)        # 10 outputs for 10 buttons

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))  # sigmoid since outputs are 0/1
        return x
