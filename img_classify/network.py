# -*- coding: utf-8 -*-
"""
Create Date Time : 2025/11/14 20:03
Create User : sunny
Desc : neural network code structure
"""

import torch.nn as nn
from torchvision import models


class ImageClassifyNetwork(nn.Module):
    def __init__(self, num_classes, in_channels=3):
        """
        Model structure initialization:
        primarily defines the module objects used in the model structure.
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d(8)
        )

        self.classify = nn.Linear(in_features=64 * 8 * 8, out_features=num_classes)

    def forward(self, x):
        """
        Forward execution method.
        :param x: [N,C,H,W] batched image data. N images, C channels per image, image size H*W.
        :return:
        """
        # 1. Convolutional feature extraction [N,C,H,W] --> [N,64,8,8]
        x = self.features(x)

        # 2. Flatten [N,64,8,8] --> [N,64*8*8]
        x = x.flatten(1, -1)

        # 3. Fully connected layer for classification decision, resulting in confidence scores for each class [N,num_classes]
        score = self.classify(x)
        return score

class VGGImageClassifyNetwork(nn.Module):
    def __init__(self, num_classes, in_channels=3):
        super().__init__()
        # Use parameters from a pre-trained VGG model as initial weights for our current task -- Transfer learning
        self.vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT)
        del self.vgg.classifier[-1] # Delete the last fully connected layer
        self.classify = nn.Linear(in_features=4096, out_features=num_classes)

    def forward(self, image):
        # 1. Extract VGG features
        features = self.vgg(image)
        # 2. Classification decision to get confidence scores
        score = self.classify(features)
        return score

def build_network(**kwargs):
    return VGGImageClassifyNetwork(
        num_classes=kwargs['num_classes'],
        in_channels=kwargs['in_channels']
    )
