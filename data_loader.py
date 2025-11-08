"""
Data loading and preprocessing module for Plant Disease Detector.
Handles dataset organization, augmentation, and DataLoader creation.
"""

import os
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
import numpy as np


class PlantDiseaseDataset(Dataset):
    """Custom dataset class for plant disease images."""
    
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (str): Root directory containing class folders
            transform (callable, optional): Optional transform to be applied on images
        """
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        self.class_names = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.class_names)}
        
        for class_name in self.class_names:
            class_path = os.path.join(root_dir, class_name)
            if os.path.isdir(class_path):
                for img_name in os.listdir(class_path):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.images.append(os.path.join(class_path, img_name))
                        self.labels.append(self.class_to_idx[class_name])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_data_transforms():
    """
    Define data augmentation and normalization transforms.
    
    Returns:
        tuple: (train_transform, val_transform)
    """
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform


def create_data_loaders(train_dir, val_dir, batch_size=32, num_workers=4):
    """
    Create DataLoaders for training and validation.
    
    Args:
        train_dir (str): Path to training data directory
        val_dir (str): Path to validation data directory
        batch_size (int): Batch size for DataLoader
        num_workers (int): Number of worker processes for data loading
    
    Returns:
        tuple: (train_loader, val_loader, num_classes, class_names)
    """
    train_transform, val_transform = get_data_transforms()
    
    if os.path.exists(train_dir):
        train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=num_workers,
            pin_memory=True
        )
        num_classes = len(train_dataset.classes)
        class_names = train_dataset.classes
    else:
        print(f"Warning: {train_dir} not found. Creating placeholder...")
        train_loader = None
        num_classes = 38  # PlantVillage default
        class_names = [f"class_{i}" for i in range(num_classes)]
    
    if os.path.exists(val_dir):
        val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=True
        )
    else:
        print(f"Warning: {val_dir} not found. Creating placeholder...")
        val_loader = None
    
    return train_loader, val_loader, num_classes, class_names


def get_prediction_transform():
    """
    Get transform for single image prediction.
    
    Returns:
        transforms.Compose: Transform pipeline for prediction
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


if __name__ == "__main__":
    # Test the data loader
    print("Testing data loader...")
    train_dir = "data/train"
    val_dir = "data/val"
    
    if os.path.exists(train_dir) and os.path.exists(val_dir):
        train_loader, val_loader, num_classes, class_names = create_data_loaders(
            train_dir, val_dir, batch_size=16
        )
        print(f"Number of classes: {num_classes}")
        print(f"Class names: {class_names[:5]}...")
        print(f"Training batches: {len(train_loader)}")
        print(f"Validation batches: {len(val_loader)}")
    else:
        print("Please organize your dataset in data/train and data/val folders")
