import torch.nn as nn
from .utils import ReverseLayerF

class Extractor(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super(Extractor, self).__init__()
        self.extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.extractor(x)

class Classifier(nn.Module):
    def __init__(self, hidden_dim=256, n_classes=2):
        super(Classifier, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 100),
            nn.ReLU(),
            nn.Linear(100, n_classes)
        )

    def forward(self, x):
        return self.classifier(x)

class Discriminator(nn.Module):
    def __init__(self, hidden_dim=256):
        super(Discriminator, self).__init__()
        self.discriminator = nn.Sequential(
            nn.Linear(hidden_dim, 100),
            nn.ReLU(),
            nn.Linear(100, 2)
        )

    def forward(self, input_feature, alpha):
        reversed_input = ReverseLayerF.apply(input_feature, alpha)
        return self.discriminator(reversed_input)