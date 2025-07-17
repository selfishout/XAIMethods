# XAI Visualization Project

This project demonstrates four popular Explainable AI (XAI) methods—Grad-CAM, Saliency Maps, Integrated Gradients, and LIME—applied to a pretrained image classifier. It generates and visualizes heatmaps for sample images, saving overlays and saliency maps for comparison.

## Features
- Implements and applies 4 XAI methods: Grad-CAM, Saliency, Integrated Gradients, and LIME
- Visualizes and saves heatmaps for 3–5 sample images
- Overlays heatmaps on original images
- Optionally compares results side-by-side

## Tech Stack
- Python 3.8+
- PyTorch + torchvision
- Captum
- LIME
- matplotlib, numpy, opencv-python

## Setup
```bash
pip install -r requirements.txt
```

## Usage
Run the main script to generate and visualize explanations:
```bash
python main.py
```

Outputs will be saved in the `outputs/` directory.

## Directory Structure
```
xai-visualization/
├── data/                # Sample images
├── notebooks/           # (Optional) Jupyter notebooks for experiments
├── src/                 # Core implementation
│   ├── grad_cam.py
│   ├── saliency.py
│   ├── integrated_gradients.py
│   ├── lime_explainer.py
│   └── utils.py
├── outputs/             # Saved heatmaps and overlays
├── requirements.txt
├── README.md
└── main.py              # Script to run everything
``` 