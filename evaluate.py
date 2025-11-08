"""
Evaluation module for Plant Disease Detector.
Generates confusion matrix and classification report.
"""

import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

from model import create_model
from data_loader import create_data_loaders


def evaluate_model(model, data_loader, device, class_names):
    """
    Evaluate model and generate predictions.
    
    Args:
        model: PyTorch model
        data_loader: DataLoader for evaluation
        device: Device to run on
        class_names: List of class names
    
    Returns:
        tuple: (all_labels, all_predictions)
    """
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(data_loader, desc="Evaluating"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return np.array(all_labels), np.array(all_predictions)


def plot_confusion_matrix(labels, predictions, class_names, save_path):
    """
    Plot and save confusion matrix.
    
    Args:
        labels: True labels
        predictions: Predicted labels
        class_names: List of class names
        save_path: Path to save the plot
    """
    cm = confusion_matrix(labels, predictions)
    
    # Calculate percentages
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # Create figure
    fig, ax = plt.subplots(figsize=(max(12, len(class_names) * 0.5), 
                                    max(10, len(class_names) * 0.5)))
    
    # Plot heatmap
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage (%)'}, ax=ax)
    
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title('Confusion Matrix (%)', fontsize=14, fontweight='bold')
    
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to {save_path}")
    plt.close()


def plot_per_class_accuracy(labels, predictions, class_names, save_path):
    """
    Plot per-class accuracy bar chart.
    
    Args:
        labels: True labels
        predictions: Predicted labels
        class_names: List of class names
        save_path: Path to save the plot
    """
    cm = confusion_matrix(labels, predictions)
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    
    # Sort by accuracy
    sorted_indices = np.argsort(per_class_acc)
    sorted_classes = [class_names[i] for i in sorted_indices]
    sorted_acc = per_class_acc[sorted_indices]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, max(8, len(class_names) * 0.3)))
    
    colors = ['#d32f2f' if acc < 50 else '#f57c00' if acc < 75 else '#388e3c' 
              for acc in sorted_acc]
    
    y_pos = np.arange(len(sorted_classes))
    ax.barh(y_pos, sorted_acc, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_classes)
    ax.set_xlabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Per-Class Accuracy', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 100)
    
    for i, v in enumerate(sorted_acc):
        ax.text(v + 1, i, f'{v:.1f}%', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Per-class accuracy plot saved to {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Evaluate Plant Disease Detector')
    parser.add_argument('--val_dir', type=str, default='data/val',
                       help='Path to validation data directory')
    parser.add_argument('--model', type=str, default='assets/trained_model/best_model.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--model_type', type=str, default='mobilenet',
                       choices=['cnn', 'mobilenet', 'resnet18'],
                       help='Model architecture type')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for evaluation')
    parser.add_argument('--save_dir', type=str, default='assets/trained_model',
                       help='Directory to save evaluation results')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    checkpoint = torch.load(args.model, map_location=device)
    class_names = checkpoint.get('class_names', [])
    num_classes = len(class_names)
    
    model = create_model(args.model_type, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"Model loaded successfully!")
    print(f"Number of classes: {num_classes}")
    
    # Load validation data
    print("\nLoading validation dataset...")
    _, val_loader, _, _ = create_data_loaders(
        'data/train', args.val_dir, batch_size=args.batch_size
    )
    
    if val_loader is None:
        print(f"Error: Validation data not found at {args.val_dir}")
        return
    
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Evaluate model
    print("\nEvaluating model...")
    labels, predictions = evaluate_model(model, val_loader, device, class_names)
    
    # Calculate overall accuracy
    accuracy = (labels == predictions).mean() * 100
    print(f"\n{'='*60}")
    print(f"Overall Accuracy: {accuracy:.2f}%")
    print(f"{'='*60}")
    
    # Generate classification report
    print("\nClassification Report:")
    print(classification_report(labels, predictions, target_names=class_names))
    
    # Save classification report
    report = classification_report(labels, predictions, target_names=class_names)
    report_path = os.path.join(args.save_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(f"Overall Accuracy: {accuracy:.2f}%\n\n")
        f.write(report)
    print(f"✓ Classification report saved to {report_path}")
    
    # Plot confusion matrix
    print("\nGenerating confusion matrix...")
    cm_path = os.path.join(args.save_dir, 'confusion_matrix.png')
    plot_confusion_matrix(labels, predictions, class_names, cm_path)
    
    # Plot per-class accuracy
    print("Generating per-class accuracy plot...")
    acc_path = os.path.join(args.save_dir, 'per_class_accuracy.png')
    plot_per_class_accuracy(labels, predictions, class_names, acc_path)
    
    print("\n✓ Evaluation completed successfully!")


if __name__ == "__main__":
    main()
