"""
Model architecture module for Plant Disease Detector.
Supports both custom CNN and transfer learning approaches.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class PlantDiseaseCNN(nn.Module):
    """Custom CNN architecture for plant disease classification."""
    
    def __init__(self, num_classes=38):
        """
        Args:
            num_classes (int): Number of disease classes
        """
        super(PlantDiseaseCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
            
            # Conv Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
            
            # Conv Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.3),
            
            # Conv Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.3),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 14 * 14, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class MobileNetV2Model(nn.Module):
    """Transfer learning model using MobileNetV2."""
    
    def __init__(self, num_classes=38, pretrained=True):
        """
        Args:
            num_classes (int): Number of disease classes
            pretrained (bool): Whether to use pretrained weights
        """
        super(MobileNetV2Model, self).__init__()
        
        self.model = models.mobilenet_v2(pretrained=pretrained)
        
        # Freeze early layers
        for param in self.model.features[:10].parameters():
            param.requires_grad = False
        
        # Replace classifier
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.model(x)


class ResNet18Model(nn.Module):
    """Transfer learning model using ResNet18."""
    
    def __init__(self, num_classes=38, pretrained=True):
        """
        Args:
            num_classes (int): Number of disease classes
            pretrained (bool): Whether to use pretrained weights
        """
        super(ResNet18Model, self).__init__()
        
        self.model = models.resnet18(pretrained=pretrained)
        
        # Freeze early layers
        for param in list(self.model.parameters())[:-20]:
            param.requires_grad = False
        
        # Replace final fully connected layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.model(x)


def create_model(model_type='mobilenet', num_classes=38, pretrained=True):
    """
    Factory function to create model based on type.
    
    Args:
        model_type (str): Type of model ('cnn', 'mobilenet', 'resnet18')
        num_classes (int): Number of output classes
        pretrained (bool): Whether to use pretrained weights (for transfer learning)
    
    Returns:
        nn.Module: Created model
    """
    if model_type.lower() == 'cnn':
        model = PlantDiseaseCNN(num_classes=num_classes)
    elif model_type.lower() == 'mobilenet':
        model = MobileNetV2Model(num_classes=num_classes, pretrained=pretrained)
    elif model_type.lower() == 'resnet18':
        model = ResNet18Model(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model


if __name__ == "__main__":
    # Test model creation
    print("Testing model architectures...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    for model_type in ['cnn', 'mobilenet', 'resnet18']:
        print(f"\n{model_type.upper()} Model:")
        model = create_model(model_type, num_classes=38)
        model = model.to(device)
        
        # Test forward pass
        dummy_input = torch.randn(2, 3, 224, 224).to(device)
        output = model(dummy_input)
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {output.shape}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
