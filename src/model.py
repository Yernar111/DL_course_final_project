import torch.nn as nn
from torchvision.models import resnet18
from torchvision.models import ResNet18_Weights

from config import NUM_CLASSES, DROPOUT

class SimpleCNN(nn.Module):
    def __init__(self, input_dim=128, output_dim=NUM_CLASSES, dropout=DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(input_dim, output_dim)
        )
    def forward(self, x):
        return self.net(x)

def build_model(baseline=True, frozen=True):
    if baseline:
        return SimpleCNN()

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    if frozen:
        for param in model.parameters():
            param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model

