# model1.py
import torch
import torch.nn as nn
import torch.nn.functional as F




class Model1CNN(nn.Module):
    def __init__(self):
        super(Model1CNN, self).__init__()
        # First block
        self.conv1 = nn.Conv2d(1, 16, 3)
        self.bn1 = nn.BatchNorm2d(16)
        
        # Second block
        self.conv2 = nn.Conv2d(16, 16, 3)
        self.bn2 = nn.BatchNorm2d(16)
        
        # Third block
        self.conv3 = nn.Conv2d(16, 16, 3)
        self.bn3 = nn.BatchNorm2d(16)
        
        # Fourth block
        self.conv4 = nn.Conv2d(16, 16, 3)
        self.bn4 = nn.BatchNorm2d(16)
        
        # Fifth block
        self.conv5 = nn.Conv2d(16, 16, 3)
        self.bn5 = nn.BatchNorm2d(16)
        
        # Sixth block
        self.conv6 = nn.Conv2d(16, 16, 3)
        
        # Final 1x1 conv
        self.conv7 = nn.Conv2d(16, 10, 1)
        
        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        # First block
        x = self.conv1(x)
        x = F.relu(x)
        x = self.bn1(x)
        
        # Second block
        x = self.conv2(x)
        x = F.relu(x)
        x = self.bn2(x)
        
        # Third block
        x = self.conv3(x)
        x = F.relu(x)
        x = self.bn3(x)
        
        # Fourth block
        x = self.conv4(x)
        x = F.relu(x)
        x = self.bn4(x)
        
        # Fifth block
        x = self.conv5(x)
        x = F.relu(x)
        x = self.bn5(x)
        
        # Sixth block
        x = self.conv6(x)
        
        # Final 1x1 conv
        x = self.conv7(x)
        
        # Global Average Pooling
        x = self.gap(x)
        x = x.view(-1, 10)
        
        return F.log_softmax(x, dim=1)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)