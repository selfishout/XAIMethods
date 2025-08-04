#!/usr/bin/env python3
"""
Test script for the XAI Metrics framework.
This script verifies that all metrics are working correctly.
"""

import torch
import numpy as np
import sys
import os

# Add the current directory to the path so we can import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.metrics import XAIMetrics
from torchvision import models

def test_metrics_initialization():
    """Test that the metrics class can be initialized"""
    print("Testing metrics initialization...")
    
    # Create a simple model
    model = models.resnet18(pretrained=True)
    model.eval()
    
    # Initialize metrics
    metrics = XAIMetrics(model, device='cpu')
    
    assert metrics.model is not None
    assert metrics.device == 'cpu'
    print("✓ Metrics initialization passed")

def test_faithfulness_metrics():
    """Test faithfulness metrics computation"""
    print("Testing faithfulness metrics...")
    
    # Setup
    model = models.resnet18(pretrained=True)
    model.eval()
    metrics = XAIMetrics(model, device='cpu')
    
    # Create sample data
    input_tensor = torch.randn(1, 3, 224, 224)
    attribution_map = np.random.rand(224, 224)
    
    # Get prediction
    with torch.no_grad():
        output = model(input_tensor)
        pred_class = output.argmax(dim=1).item()
    
    # Compute faithfulness metrics
    faithfulness_metrics = metrics.faithfulness_metrics(input_tensor, attribution_map, pred_class)
    
    # Check that all required keys are present
    required_keys = ['monotonicity', 'sufficiency', 'necessity', 'original_confidence']
    for key in required_keys:
        assert key in faithfulness_metrics, "Missing key: {}".format(key)
    
    # Check value ranges
    assert -1 <= faithfulness_metrics['monotonicity'] <= 1
    assert 0 <= faithfulness_metrics['sufficiency'] <= 1
    assert 0 <= faithfulness_metrics['necessity'] <= 1
    assert 0 <= faithfulness_metrics['original_confidence'] <= 1
    
    print("✓ Faithfulness metrics passed")

def test_localization_metrics():
    """Test localization metrics computation"""
    print("Testing localization metrics...")
    
    # Setup
    model = models.resnet18(pretrained=True)
    model.eval()
    metrics = XAIMetrics(model, device='cpu')
    
    # Create sample attribution map
    attribution_map = np.random.rand(224, 224)
    
    # Compute localization metrics
    localization_metrics = metrics.localization_metrics(attribution_map)
    
    # Check that all required keys are present
    required_keys = ['pointing_game', 'iou', 'attribution_mass']
    for key in required_keys:
        assert key in localization_metrics, "Missing key: {}".format(key)
    
    # Check value ranges
    assert isinstance(localization_metrics['pointing_game'], bool)
    assert 0 <= localization_metrics['iou'] <= 1
    assert 0 <= localization_metrics['attribution_mass'] <= 1
    
    print("✓ Localization metrics passed")

def test_insertion_deletion_metrics():
    """Test insertion/deletion metrics computation"""
    print("Testing insertion/deletion metrics...")
    
    # Setup
    model = models.resnet18(pretrained=True)
    model.eval()
    metrics = XAIMetrics(model, device='cpu')
    
    # Create sample data
    input_tensor = torch.randn(1, 3, 224, 224)
    attribution_map = np.random.rand(224, 224)
    
    # Get prediction
    with torch.no_grad():
        output = model(input_tensor)
        pred_class = output.argmax(dim=1).item()
    
    # Compute insertion/deletion metrics
    insertion_deletion_metrics = metrics.insertion_deletion_metrics(
        input_tensor, attribution_map, pred_class
    )
    
    # Check that all required keys are present
    required_keys = ['deletion_auc', 'insertion_auc', 'deletion_curve', 'insertion_curve', 'original_confidence']
    for key in required_keys:
        assert key in insertion_deletion_metrics, "Missing key: {}".format(key)
    
    # Check value ranges
    assert 0 <= insertion_deletion_metrics['deletion_auc'] <= 1
    assert 0 <= insertion_deletion_metrics['insertion_auc'] <= 1
    assert 0 <= insertion_deletion_metrics['original_confidence'] <= 1
    
    # Check curve data
    deletion_steps, deletion_confidences = insertion_deletion_metrics['deletion_curve']
    insertion_steps, insertion_confidences = insertion_deletion_metrics['insertion_curve']
    
    assert len(deletion_steps) > 0
    assert len(deletion_confidences) > 0
    assert len(insertion_steps) > 0
    assert len(insertion_confidences) > 0
    
    print("✓ Insertion/deletion metrics passed")

def test_compute_all_metrics():
    """Test the compute_all_metrics function"""
    print("Testing compute_all_metrics...")
    
    # Setup
    model = models.resnet18(pretrained=True)
    model.eval()
    metrics = XAIMetrics(model, device='cpu')
    
    # Create sample data
    input_tensor = torch.randn(1, 3, 224, 224)
    attribution_map = np.random.rand(224, 224)
    
    # Get prediction
    with torch.no_grad():
        output = model(input_tensor)
        pred_class = output.argmax(dim=1).item()
    
    # Compute all metrics
    all_metrics = metrics.compute_all_metrics(input_tensor, attribution_map, pred_class)
    
    # Check that all categories are present
    required_categories = ['faithfulness', 'localization', 'insertion_deletion']
    for category in required_categories:
        assert category in all_metrics, "Missing category: {}".format(category)
    
    print("✓ Compute all metrics passed")

def test_mask_application():
    """Test the _apply_mask function"""
    print("Testing mask application...")
    
    # Setup
    model = models.resnet18(pretrained=True)
    model.eval()
    metrics = XAIMetrics(model, device='cpu')
    
    # Create sample data
    input_tensor = torch.randn(1, 3, 224, 224)
    mask = np.random.rand(224, 224) > 0.5  # Binary mask
    
    # Apply mask
    masked_input = metrics._apply_mask(input_tensor, mask)
    
    # Check that the output has the same shape as input
    assert masked_input.shape == input_tensor.shape
    
    # Check that the output is a tensor
    assert isinstance(masked_input, torch.Tensor)
    
    print("✓ Mask application passed")

def run_all_tests():
    """Run all tests"""
    print("🧪 Running XAI Metrics Tests")
    print("=" * 40)
    
    try:
        test_metrics_initialization()
        test_faithfulness_metrics()
        test_localization_metrics()
        test_insertion_deletion_metrics()
        test_compute_all_metrics()
        test_mask_application()
        
        print("\n✅ All tests passed!")
        print("The metrics framework is working correctly.")
        
    except Exception as e:
        print("\n❌ Test failed: {}".format(e))
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1) 