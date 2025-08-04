#!/usr/bin/env python3
"""
Example usage of the XAI Metrics framework.
This script demonstrates how to use the metrics module independently.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms
from PIL import Image
import os

# Import our metrics module
from src.metrics import XAIMetrics

def load_example_model():
    """Load a pretrained model for demonstration"""
    model = models.resnet18(pretrained=True)
    model.eval()
    return model

def create_sample_attribution_map(size=(224, 224), method='random'):
    """Create sample attribution maps for demonstration"""
    if method == 'random':
        # Random attribution map
        attribution = np.random.rand(*size)
    elif method == 'center_focus':
        # Attribution focused on center
        h, w = size
        y, x = np.ogrid[:h, :w]
        center_y, center_x = h // 2, w // 2
        sigma = min(h, w) // 8
        attribution = np.exp(-((x - center_x)**2 + (y - center_y)**2) / (2 * sigma**2))
    elif method == 'corner_focus':
        # Attribution focused on corner
        h, w = size
        y, x = np.ogrid[:h, :w]
        corner_y, corner_x = h // 4, w // 4
        sigma = min(h, w) // 8
        attribution = np.exp(-((x - corner_x)**2 + (y - corner_y)**2) / (2 * sigma**2))
    
    # Normalize to [0, 1]
    attribution = (attribution - attribution.min()) / (attribution.max() - attribution.min() + 1e-8)
    return attribution

def create_sample_input():
    """Create a sample input tensor"""
    # Create a random image tensor
    input_tensor = torch.randn(1, 3, 224, 224)
    return input_tensor

def demonstrate_metrics():
    """Demonstrate the metrics framework"""
    print("🚀 XAI Metrics Framework Demonstration")
    print("=" * 50)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = load_example_model().to(device)
    print("✓ Loaded pretrained ResNet18 model")
    
    # Initialize metrics calculator
    metrics_calculator = XAIMetrics(model, device)
    print("✓ Initialized metrics calculator")
    
    # Create sample input
    input_tensor = create_sample_input().to(device)
    
    # Get model prediction
    with torch.no_grad():
        output = model(input_tensor)
        pred_class = output.argmax(dim=1).item()
        confidence = torch.softmax(output, dim=1)[0, pred_class].item()
    
    print(f"✓ Model prediction: Class {pred_class} with confidence {confidence:.3f}")
    
    # Test different attribution maps
    attribution_methods = ['random', 'center_focus', 'corner_focus']
    
    results = {}
    
    for method in attribution_methods:
        print(f"\n📊 Testing {method} attribution map...")
        
        # Create attribution map
        attribution_map = create_sample_attribution_map(method=method)
        
        # Compute all metrics
        metrics = metrics_calculator.compute_all_metrics(
            input_tensor, attribution_map, pred_class
        )
        
        results[method] = metrics
        
        # Print results
        print(f"  Faithfulness:")
        print(f"    Monotonicity: {metrics['faithfulness']['monotonicity']:.3f}")
        print(f"    Sufficiency: {metrics['faithfulness']['sufficiency']:.3f}")
        print(f"    Necessity: {metrics['faithfulness']['necessity']:.3f}")
        
        print(f"  Localization:")
        print(f"    Pointing Game: {metrics['localization']['pointing_game']}")
        print(f"    IoU: {metrics['localization']['iou']:.3f}")
        print(f"    Attribution Mass: {metrics['localization']['attribution_mass']:.3f}")
        
        print(f"  Insertion/Deletion:")
        print(f"    Deletion AUC: {metrics['insertion_deletion']['deletion_auc']:.3f}")
        print(f"    Insertion AUC: {metrics['insertion_deletion']['insertion_auc']:.3f}")
    
    # Create comparison plots
    print("\n📈 Creating comparison plots...")
    
    # Plot insertion/deletion curves for all methods
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, method in enumerate(attribution_methods):
        metrics = results[method]
        deletion_steps, deletion_confidences = metrics['insertion_deletion']['deletion_curve']
        insertion_steps, insertion_confidences = metrics['insertion_deletion']['insertion_curve']
        original_confidence = metrics['insertion_deletion']['original_confidence']
        
        axes[i].plot(deletion_steps, deletion_confidences, 'r-', label='Deletion', linewidth=2)
        axes[i].plot(insertion_steps, insertion_confidences, 'b-', label='Insertion', linewidth=2)
        axes[i].axhline(y=original_confidence, color='g', linestyle='--', label='Original Confidence')
        axes[i].set_xlabel('Fraction of Pixels')
        axes[i].set_ylabel('Model Confidence')
        axes[i].set_title(f'{method.replace("_", " ").title()}')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('example_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved comparison plot to 'example_comparison.png'")
    
    # Create attribution map visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, method in enumerate(attribution_methods):
        attribution_map = create_sample_attribution_map(method=method)
        im = axes[i].imshow(attribution_map, cmap='hot')
        axes[i].set_title(f'{method.replace("_", " ").title()}')
        axes[i].axis('off')
        plt.colorbar(im, ax=axes[i])
    
    plt.tight_layout()
    plt.savefig('example_attributions.png', dpi=300, bbox_inches='tight')
    print("✓ Saved attribution maps to 'example_attributions.png'")
    
    print("\n✅ Demonstration completed!")
    print("Check the generated PNG files for visualizations.")

def demonstrate_custom_usage():
    """Demonstrate custom usage of individual metrics"""
    print("\n🔧 Custom Metrics Usage Example")
    print("=" * 40)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_example_model().to(device)
    metrics_calculator = XAIMetrics(model, device)
    
    # Create sample data
    input_tensor = create_sample_input().to(device)
    attribution_map = create_sample_attribution_map(method='center_focus')
    
    with torch.no_grad():
        output = model(input_tensor)
        pred_class = output.argmax(dim=1).item()
    
    # Example 1: Compute only faithfulness metrics
    print("1. Computing only faithfulness metrics...")
    faithfulness_metrics = metrics_calculator.faithfulness_metrics(
        input_tensor, attribution_map, pred_class
    )
    print(f"   Monotonicity: {faithfulness_metrics['monotonicity']:.3f}")
    
    # Example 2: Compute only localization metrics
    print("2. Computing only localization metrics...")
    localization_metrics = metrics_calculator.localization_metrics(attribution_map)
    print(f"   Pointing Game: {localization_metrics['pointing_game']}")
    
    # Example 3: Compute only insertion/deletion metrics
    print("3. Computing only insertion/deletion metrics...")
    insertion_deletion_metrics = metrics_calculator.insertion_deletion_metrics(
        input_tensor, attribution_map, pred_class
    )
    print(f"   Deletion AUC: {insertion_deletion_metrics['deletion_auc']:.3f}")
    
    # Example 4: Plot insertion/deletion curves
    print("4. Plotting insertion/deletion curves...")
    metrics_calculator.plot_insertion_deletion_curves(
        insertion_deletion_metrics, 'Custom Example', 'custom_curves.png'
    )
    print("   ✓ Saved to 'custom_curves.png'")
    
    print("\n✅ Custom usage demonstration completed!")

if __name__ == "__main__":
    # Run the main demonstration
    demonstrate_metrics()
    
    # Run the custom usage demonstration
    demonstrate_custom_usage()
    
    print("\n🎉 All demonstrations completed!")
    print("You can now use the metrics framework in your own projects.") 