# Mac Installation Guide for XAI Methods

This guide provides specific instructions for installing and running the XAI Methods framework on macOS.

## Prerequisites

### Python Version
- Python 3.8 or higher (recommended: Python 3.9+)
- Check your Python version: `python3 --version`

### Package Manager
- pip (comes with Python)
- Optional: conda (if you prefer Anaconda)

## Installation Options

### Option 1: Standard Installation (Recommended)

```bash
# Clone the repository
git clone <repository-url>
cd XAIMethods-main/xai-visualization

# Create a virtual environment (recommended)
python3 -m venv xai_env
source xai_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Using Conda

```bash
# Create conda environment
conda create -n xai_env python=3.9
conda activate xai_env

# Install PyTorch with MPS support (for Apple Silicon)
conda install pytorch torchvision -c pytorch

# Install other dependencies
pip install -r requirements.txt
```

### Option 3: Manual PyTorch Installation (Apple Silicon Macs)

For Apple Silicon Macs (M1/M2), you might want to install PyTorch with MPS support:

```bash
# Install PyTorch with MPS support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
pip install -r requirements.txt
```

## GPU Support

### Apple Silicon (M1/M2) Macs
- **MPS (Metal Performance Shaders)**: Automatically detected and used
- **Performance**: Significantly faster than CPU for most operations
- **Compatibility**: Works with most PyTorch operations

### Intel Macs
- **CPU**: Default fallback
- **Performance**: Slower but fully compatible
- **CUDA**: Not available on Mac

## Verification

### Test Installation
```bash
# Run the test script
python test_metrics.py
```

### Check GPU Support
```python
import torch

# Check available devices
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"MPS available: {torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False}")

# Test MPS if available
if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = torch.device('mps')
    x = torch.randn(3, 3).to(device)
    print(f"MPS tensor: {x}")
```

## Troubleshooting

### Common Issues

#### 1. Import Errors
```bash
# If you get import errors, make sure you're in the right directory
cd xai-visualization
python -c "import torch; print('PyTorch installed successfully')"
```

#### 2. MPS Issues
If MPS doesn't work, fall back to CPU:
```python
# In your code, you can force CPU usage
device = torch.device('cpu')
```

#### 3. Memory Issues
For large models or datasets:
```python
# Reduce batch size or image size
# Use CPU if MPS runs out of memory
```

#### 4. Package Conflicts
```bash
# Create a fresh environment
python3 -m venv fresh_env
source fresh_env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Performance Tips

1. **Use MPS when available**: Automatically detected in the code
2. **Batch processing**: Process multiple images together when possible
3. **Memory management**: Close matplotlib figures to free memory
4. **CPU fallback**: If MPS causes issues, the code will automatically use CPU

## Running the Framework

### Basic Usage
```bash
# Run the main evaluation
python main.py
```

### Example Usage
```bash
# Run the example script
python example_usage.py
```

### Test the Installation
```bash
# Run tests
python test_metrics.py
```

## Expected Output

When running successfully, you should see:
```
Using Apple Silicon GPU (MPS)  # or "Using CPU (no GPU acceleration)"
Loaded pretrained ResNet18 model.
✓ All tests passed!
```

## Support

If you encounter issues:
1. Check the Python version: `python3 --version`
2. Verify PyTorch installation: `python3 -c "import torch; print(torch.__version__)"`
3. Check MPS availability: `python3 -c "import torch; print(torch.backends.mps.is_available())"`
4. Review the error messages and try the troubleshooting steps above 