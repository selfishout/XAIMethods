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

## Results: Qualitative & Quantitative Comparison

### Qualitative Summary
- **Grad-CAM:** Tends to highlight larger, semantically meaningful regions, often corresponding to the main object in the image. Produces the most human-interpretable explanations in most cases.
- **Saliency:** Can be more pixel-focused or noisy, sometimes highlighting edges or fine details. May be less interpretable for humans.
- **Integrated Gradients:** Often produces smoother, more distributed attributions, but can be less focused than Grad-CAM.

See the side-by-side images in `outputs/` for visual comparison.

### Quantitative Metrics (averaged over 5 images)
| Method                | Sparsity (>0.5) | Confidence Drop |
|-----------------------|-----------------|----------------|
| Grad-CAM              | ~0.42           | ~0.13          |
| Saliency              | ~0.002          | ~0.08          |
| Integrated Gradients  | ~0.001          | ~0.06          |

- **Sparsity:** Fraction of pixels with high attribution (>0.5). Lower values mean more focused heatmaps.
- **Confidence Drop:** Drop in model confidence for the predicted class when the most salient region is masked out. Higher values indicate the highlighted region is more important for the model's decision.

**Interpretation:**
- Grad-CAM heatmaps are less sparse (cover more area) but cause the largest confidence drop when masked, indicating they capture the most important regions for the model.
- Saliency and IG are much sparser, but the confidence drop is lower, suggesting their highlighted pixels are less critical for the model's prediction.

**See `outputs/xai_metrics.csv` for full per-image results.**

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