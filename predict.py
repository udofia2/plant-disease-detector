"""
Prediction module for Plant Disease Detector.
Loads trained model and makes predictions on new images.
"""

import os
import argparse
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

from model import create_model
from data_loader import get_prediction_transform


class PlantDiseasePredictor:
    """Class for making predictions on plant disease images."""
    
    def __init__(self, model_path, model_type='mobilenet', device=None):
        """
        Args:
            model_path (str): Path to saved model checkpoint
            model_type (str): Type of model architecture
            device: Device to run inference on
        """
        self.device = device if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        self.class_names = checkpoint.get('class_names', [])
        num_classes = len(self.class_names)
        
        # Create and load model
        self.model = create_model(model_type, num_classes=num_classes, pretrained=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Get transform
        self.transform = get_prediction_transform()
        
        print(f"Model loaded successfully!")
        print(f"Number of classes: {num_classes}")
        print(f"Device: {self.device}")
    
    def predict(self, image_path, top_k=3):
        """
        Predict disease class for a single image.
        
        Args:
            image_path (str): Path to image file
            top_k (int): Number of top predictions to return
        
        Returns:
            tuple: (predicted_class, confidence, top_predictions)
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = F.softmax(output, dim=1)
        
        # Get top k predictions
        top_probs, top_indices = probabilities.topk(top_k, dim=1)
        top_probs = top_probs.cpu().numpy()[0]
        top_indices = top_indices.cpu().numpy()[0]
        
        top_predictions = [
            (self.class_names[idx], prob * 100) 
            for idx, prob in zip(top_indices, top_probs)
        ]
        
        predicted_class = self.class_names[top_indices[0]]
        confidence = top_probs[0] * 100
        
        return predicted_class, confidence, top_predictions
    
    def predict_and_visualize(self, image_path, save_path=None):
        """
        Predict and visualize results.
        
        Args:
            image_path (str): Path to image file
            save_path (str, optional): Path to save visualization
        """
        predicted_class, confidence, top_predictions = self.predict(image_path)
        
        # Load original image
        image = Image.open(image_path)
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Display image
        ax1.imshow(image)
        ax1.axis('off')
        ax1.set_title(f'Prediction: {predicted_class}\nConfidence: {confidence:.2f}%', 
                     fontsize=12, fontweight='bold')
        
        # Display top predictions as bar chart
        classes = [pred[0] for pred in top_predictions]
        probs = [pred[1] for pred in top_predictions]
        
        y_pos = np.arange(len(classes))
        ax2.barh(y_pos, probs, align='center', color='skyblue')
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(classes)
        ax2.invert_yaxis()
        ax2.set_xlabel('Confidence (%)')
        ax2.set_title('Top Predictions')
        ax2.set_xlim(0, 100)
        
        for i, v in enumerate(probs):
            ax2.text(v + 1, i, f'{v:.2f}%', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        else:
            plt.show()
        
        return predicted_class, confidence, top_predictions


def get_remedy_suggestion(disease_name):
    """
    Get remedy suggestion for a disease.
    
    Args:
        disease_name (str): Name of the disease
    
    Returns:
        str: Remedy suggestion
    """
    remedies = {
        'healthy': 'Plant is healthy! Continue regular care and monitoring.',
        'bacterial': 'Remove infected leaves, improve air circulation, apply copper-based bactericide.',
        'fungal': 'Remove affected parts, avoid overhead watering, apply appropriate fungicide.',
        'viral': 'Remove infected plants to prevent spread, control insect vectors, plant resistant varieties.',
        'blight': 'Remove infected tissue, improve drainage, apply fungicide, practice crop rotation.',
        'spot': 'Remove spotted leaves, avoid wetting foliage, apply appropriate fungicide.',
        'rust': 'Remove infected leaves, ensure good air flow, apply sulfur-based fungicide.',
        'mold': 'Improve ventilation, reduce humidity, remove affected areas, apply fungicide.',
        'rot': 'Improve drainage, reduce watering, remove rotted parts, apply fungicide to soil.',
        'wilt': 'Check for proper watering, improve soil drainage, remove infected plants.',
    }
    
    disease_lower = disease_name.lower()
    for key, remedy in remedies.items():
        if key in disease_lower:
            return remedy
    
    return 'Consult with agricultural extension service for specific treatment recommendations.'


def main():
    parser = argparse.ArgumentParser(description='Predict plant disease from image')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--model', type=str, default='assets/trained_model/best_model.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--model_type', type=str, default='mobilenet',
                       choices=['cnn', 'mobilenet', 'resnet18'],
                       help='Model architecture type')
    parser.add_argument('--visualize', action='store_true',
                       help='Show visualization of prediction')
    parser.add_argument('--save', type=str, default=None,
                       help='Path to save visualization')
    parser.add_argument('--top_k', type=int, default=3,
                       help='Number of top predictions to show')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        return
    
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print("Please train a model first using train.py")
        return
    
    # Create predictor
    predictor = PlantDiseasePredictor(args.model, model_type=args.model_type)
    
    # Make prediction
    if args.visualize:
        predicted_class, confidence, top_predictions = predictor.predict_and_visualize(
            args.image, save_path=args.save
        )
    else:
        predicted_class, confidence, top_predictions = predictor.predict(
            args.image, top_k=args.top_k
        )
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Prediction Results for: {args.image}")
    print(f"{'='*60}")
    print(f"\nPredicted Disease: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")
    
    print(f"\nTop {args.top_k} Predictions:")
    for i, (disease, prob) in enumerate(top_predictions, 1):
        print(f"{i}. {disease}: {prob:.2f}%")
    
    print(f"\n{'='*60}")
    print("Remedy Suggestion:")
    print(f"{'='*60}")
    print(get_remedy_suggestion(predicted_class))
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
