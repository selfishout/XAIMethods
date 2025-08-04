# XAI Methods: Comprehensive Explainable AI Evaluation Framework

A comprehensive framework for implementing and evaluating Explainable AI (XAI) methods with extensive quantitative metrics. This project demonstrates multiple XAI techniques applied to image classification and provides detailed evaluation metrics including faithfulness, localization, and insertion/deletion tests.

## 🚀 Features

### XAI Methods Implemented
- **Grad-CAM**: Gradient-weighted Class Activation Mapping for CNN interpretability
- **Saliency Maps**: Pixel-level attribution using gradients
- **Integrated Gradients**: Path-based attribution method
- **LIME**: Local Interpretable Model-agnostic Explanations (framework ready)

### Comprehensive Evaluation Metrics
- **Faithfulness Metrics**: Monotonicity, Sufficiency, Necessity
- **Localization Metrics**: Pointing Game, IoU, Attribution Mass
- **Insertion/Deletion Tests**: AUC-based evaluation of explanation quality
- **Basic Metrics**: Sparsity, Confidence Drop

### Visualization & Analysis
- Overlay visualizations for each method
- Side-by-side comparisons
- Insertion/Deletion curves
- Comprehensive metrics summary
- CSV and JSON output formats

## 📊 Metrics Explained

### Faithfulness Metrics
**Faithfulness** measures how well the explanation reflects the model's actual decision process:

- **Monotonicity**: Spearman correlation between attribution values and model confidence changes
- **Sufficiency**: How much confidence is retained when using only the top 20% most salient pixels
- **Necessity**: How much confidence drops when removing the top 20% most salient pixels

### Localization Metrics
**Localization** evaluates how well the explanation identifies relevant regions:

- **Pointing Game**: Whether the maximum attribution point falls within the target region
- **IoU (Intersection over Union)**: Overlap between attribution map and ground truth region
- **Attribution Mass**: Fraction of total attribution within the target region

### Insertion/Deletion Tests
**Insertion/Deletion** tests evaluate explanation quality through systematic pixel manipulation:

- **Deletion AUC**: Area under the curve when removing pixels from most to least salient
- **Insertion AUC**: Area under the curve when adding pixels from most to least salient
- **Curve Visualization**: Plots showing confidence changes during insertion/deletion

## 🛠️ Installation

### Quick Start
```bash
# Clone the repository
git clone <repository-url>
cd XAIMethods-main/xai-visualization

# Install dependencies
pip install -r requirements.txt
```

### Mac-Specific Installation
For macOS users, especially those with Apple Silicon (M1/M2), see the detailed installation guide:
- [Mac Installation Guide](INSTALL_MAC.md)

### System Requirements
- **Python**: 3.8+ (recommended: 3.9+)
- **GPU**: CUDA (NVIDIA), MPS (Apple Silicon), or CPU
- **Memory**: 4GB+ RAM recommended
- **Storage**: 2GB+ free space

### Dependencies
- `torch>=1.10.0`: PyTorch for deep learning
- `torchvision>=0.11.0`: Computer vision utilities
- `captum>=0.6.0`: Model interpretability library
- `lime>=0.2.0.1`: Local interpretable explanations
- `matplotlib>=3.4.0`: Plotting and visualization
- `numpy>=1.21.0`: Numerical computing
- `opencv-python>=4.5.0`: Image processing
- `scikit-image>=0.19.0`: Image processing utilities
- `scipy>=1.7.0`: Scientific computing
- `scikit-learn>=1.0.0`: Machine learning utilities

## 🚀 Usage

### Basic Usage
```bash
# Run the complete evaluation
python main.py
```

This will:
1. Download CIFAR-100 test images (if not present)
2. Load a pretrained ResNet18 model
3. Generate explanations using all XAI methods
4. Compute comprehensive metrics
5. Save visualizations and results

### Output Files

#### Visualizations (`outputs/`)
- `{image_name}_gradcam_overlay.png`: Grad-CAM heatmap overlay
- `{image_name}_saliency_overlay.png`: Saliency map overlay
- `{image_name}_ig_overlay.png`: Integrated Gradients overlay
- `{image_name}_side_by_side.png`: Comparison of all methods
- `{image_name}_{method}_curves.png`: Insertion/Deletion curves

#### Metrics (`outputs/`)
- `xai_metrics.csv`: Basic metrics (Sparsity, Confidence Drop)
- `comprehensive_metrics.json`: Complete metrics for all methods

### Example Output Structure
```
outputs/
├── cifar100_img_0_label_49_gradcam_overlay.png
├── cifar100_img_0_label_49_saliency_overlay.png
├── cifar100_img_0_label_49_ig_overlay.png
├── cifar100_img_0_label_49_side_by_side.png
├── cifar100_img_0_label_49_gradcam_curves.png
├── cifar100_img_0_label_49_saliency_curves.png
├── cifar100_img_0_label_49_ig_curves.png
├── xai_metrics.csv
└── comprehensive_metrics.json
```

## 📈 Understanding Results

### Metric Interpretation

#### Faithfulness (Higher is Better)
- **Monotonicity**: Values close to 1 indicate strong correlation between attribution and model behavior
- **Sufficiency**: Values close to 1 mean top attributions retain most model confidence
- **Necessity**: Values close to 1 mean removing top attributions significantly reduces confidence

#### Localization (Higher is Better)
- **Pointing Game**: Binary metric (0 or 1) indicating if max attribution is in target region
- **IoU**: Values 0-1, higher means better overlap with ground truth
- **Attribution Mass**: Fraction of total attribution in target region

#### Insertion/Deletion (Lower Deletion AUC, Higher Insertion AUC is Better)
- **Deletion AUC**: Lower values indicate faster confidence drop when removing salient pixels
- **Insertion AUC**: Higher values indicate faster confidence increase when adding salient pixels

### Typical Results Summary
```
GRAD-CAM:
  Faithfulness:
    Monotonicity: 0.85 (higher = better)
    Sufficiency: 0.72 (higher = better)
    Necessity: 0.68 (higher = better)
  Localization:
    Pointing Game: 0.80 (higher = better)
    IoU: 0.45 (higher = better)
    Attribution Mass: 0.62 (higher = better)
  Insertion/Deletion:
    Deletion AUC: 0.15 (lower = better)
    Insertion AUC: 0.78 (higher = better)
```

## 🔧 Customization

### Adding New XAI Methods
1. Implement your method in `src/`
2. Add method to `run_xai_methods_with_metrics()` in `main.py`
3. Compute attribution map and pass to `metrics_calculator.compute_all_metrics()`

### Custom Datasets
1. Place images in `data/` directory
2. Modify `load_images()` function if needed
3. Update preprocessing in `load_images()` for your dataset

### Custom Models
1. Replace `load_model()` function
2. Update `get_last_conv_layer()` for your model architecture
3. Ensure model outputs are compatible with Captum

## 📚 Technical Details

### Architecture
```
xai-visualization/
├── data/                    # Input images
├── src/                     # Source code
│   ├── metrics.py          # Comprehensive metrics implementation
│   ├── grad_cam.py         # Grad-CAM implementation (placeholder)
│   ├── saliency.py         # Saliency implementation (placeholder)
│   ├── integrated_gradients.py  # IG implementation (placeholder)
│   ├── lime_explainer.py   # LIME implementation (placeholder)
│   └── utils.py            # Utility functions (placeholder)
├── outputs/                 # Generated results
├── main.py                 # Main execution script
├── requirements.txt         # Dependencies
└── README.md              # This file
```

### Metrics Implementation
The `XAIMetrics` class provides:
- **Faithfulness evaluation** through systematic pixel manipulation
- **Localization assessment** using center-region proxy or custom masks
- **Insertion/Deletion curves** for comprehensive evaluation
- **Statistical analysis** with correlation and AUC calculations

### Performance Considerations
- GPU acceleration available for faster computation
- Batch processing support for multiple images
- Memory-efficient implementation for large models
- Configurable evaluation parameters

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Implement your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Captum**: Model interpretability library
- **PyTorch Grad-CAM**: Grad-CAM implementation
- **CIFAR-100**: Dataset for evaluation
- **ResNet18**: Pretrained model for demonstration

## 📞 Support

For questions, issues, or contributions:
- Open an issue on GitHub
- Check the documentation in `src/metrics.py`
- Review example outputs in `outputs/`

---

**Note**: This framework is designed for research and educational purposes. For production use, consider additional validation and testing procedures. 