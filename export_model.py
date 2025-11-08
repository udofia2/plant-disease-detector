"""
Model export module for Plant Disease Detector.
Exports trained models to ONNX and TorchScript formats.
"""

import os
import argparse
import torch

from model import create_model


def export_to_onnx(model, save_path, input_shape=(1, 3, 224, 224)):
    """
    Export model to ONNX format.
    
    Args:
        model: PyTorch model
        save_path: Path to save ONNX model
        input_shape: Input tensor shape
    """
    model.eval()
    dummy_input = torch.randn(input_shape)
    
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    print(f"✓ Model exported to ONNX: {save_path}")


def export_to_torchscript(model, save_path, input_shape=(1, 3, 224, 224)):
    """
    Export model to TorchScript format.
    
    Args:
        model: PyTorch model
        save_path: Path to save TorchScript model
        input_shape: Input tensor shape
    """
    model.eval()
    dummy_input = torch.randn(input_shape)
    
    # Trace the model
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model.save(save_path)
    print(f"✓ Model exported to TorchScript: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Export Plant Disease Detector Model')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--model_type', type=str, default='mobilenet',
                       choices=['cnn', 'mobilenet', 'resnet18'],
                       help='Model architecture type')
    parser.add_argument('--output_dir', type=str, default='assets/trained_model',
                       help='Directory to save exported models')
    parser.add_argument('--format', type=str, default='both',
                       choices=['onnx', 'torchscript', 'both'],
                       help='Export format')
    
    args = parser.parse_args()
    
    # Load model
    print("Loading model...")
    checkpoint = torch.load(args.model, map_location='cpu')
    class_names = checkpoint.get('class_names', [])
    num_classes = len(class_names)
    
    model = create_model(args.model_type, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded successfully!")
    print(f"Number of classes: {num_classes}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Export to ONNX
    if args.format in ['onnx', 'both']:
        onnx_path = os.path.join(args.output_dir, 'model.onnx')
        print(f"\nExporting to ONNX...")
        export_to_onnx(model, onnx_path)
    
    # Export to TorchScript
    if args.format in ['torchscript', 'both']:
        ts_path = os.path.join(args.output_dir, 'model_torchscript.pt')
        print(f"\nExporting to TorchScript...")
        export_to_torchscript(model, ts_path)
    
    print("\n✓ Export completed successfully!")


if __name__ == "__main__":
    main()
