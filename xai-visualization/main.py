import os
from torchvision import datasets, transforms, models
from PIL import Image
import torch
import numpy as np
import matplotlib.pyplot as plt
from captum.attr import Saliency, IntegratedGradients
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import csv

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')

# Download CIFAR-100 and save 5 images to data/
def download_cifar100_images(num_images=5):
    os.makedirs(DATA_DIR, exist_ok=True)
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    dataset = datasets.CIFAR100(root=DATA_DIR, train=False, download=True, transform=transform)
    for i in range(num_images):
        img, label = dataset[i]
        img_pil = transforms.ToPILImage()(img)
        img_pil.save(os.path.join(DATA_DIR, f'cifar100_img_{i}_label_{label}.png'))

def load_images(image_dir, image_size=(224, 224)):
    images = []
    image_paths = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.png')]
    preprocess = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    for path in image_paths:
        img = Image.open(path).convert('RGB')
        img_tensor = preprocess(img)
        images.append((img_tensor, path))
    return images

def load_model():
    model = models.resnet18(pretrained=True)
    model.eval()
    return model

def get_last_conv_layer(model):
    # For ResNet18, the last conv layer is model.layer4[1].conv2
    return model.layer4[1].conv2

def save_overlay(original_img, heatmap, out_path, alpha=0.5):
    # original_img: numpy array, shape (H, W, 3), range [0, 1]
    # heatmap: numpy array, shape (H, W), range [0, 1]
    heatmap = np.uint8(255 * heatmap)
    heatmap = np.stack([heatmap]*3, axis=2)
    overlay = np.uint8(255 * (alpha * heatmap/255 + (1-alpha) * original_img))
    Image.fromarray(overlay).save(out_path)

def tensor_to_numpy_img(tensor):
    # tensor: (3, H, W), normalized
    img = tensor.clone().detach().cpu().numpy()
    img = np.transpose(img, (1, 2, 0))
    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)
    return img

def compute_sparsity(heatmap, threshold=0.5):
    # Fraction of pixels above threshold
    return np.mean(heatmap > threshold)

def compute_confidence_drop(model, input_tensor, pred_class, mask, device):
    # Mask: 1 for salient, 0 for not
    masked_input = input_tensor.clone()
    # Downscale mask to input size if needed
    if mask.shape != input_tensor.shape[-2:]:
        from skimage.transform import resize
        mask_resized = resize(mask, input_tensor.shape[-2:], order=1, mode='reflect', anti_aliasing=True)
    else:
        mask_resized = mask
    # Zero out salient region
    for c in range(3):
        mask_arr = mask_resized
        if torch.is_tensor(mask_arr):
            mask_arr = mask_arr.cpu().numpy()
        masked_input[0, c] = masked_input[0, c] * torch.from_numpy(1 - mask_arr).to(masked_input.device)
    with torch.no_grad():
        orig_conf = torch.softmax(model(input_tensor), dim=1)[0, pred_class].item()
        masked_conf = torch.softmax(model(masked_input), dim=1)[0, pred_class].item()
    return orig_conf, masked_conf, orig_conf - masked_conf

def run_xai_methods(model, images):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    saliency = Saliency(model)
    ig = IntegratedGradients(model)
    target_layer = get_last_conv_layer(model)
    gradcam = GradCAM(model=model, target_layers=[target_layer])

    csv_path = os.path.join(OUTPUT_DIR, 'xai_metrics.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Image', 'Method', 'Sparsity (>0.5)', 'OrigConf', 'MaskedConf', 'ConfDrop'])

        for img_tensor, path in images:
            img_name = os.path.splitext(os.path.basename(path))[0]
            input_tensor = img_tensor.unsqueeze(0).to(device)
            input_tensor.requires_grad = True

            # Get prediction
            with torch.no_grad():
                output = model(input_tensor)
                pred_class = output.argmax(dim=1).item()

            # Prepare original image for overlay
            orig_img_np = tensor_to_numpy_img(img_tensor)

            # Grad-CAM
            cam = gradcam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_class)])
            cam = cam[0]  # (H, W), range [0, 1]
            gradcam_overlay = show_cam_on_image(orig_img_np, cam, use_rgb=True)
            gradcam_overlay_path = os.path.join(OUTPUT_DIR, f'{img_name}_gradcam_overlay.png')
            Image.fromarray(gradcam_overlay).save(gradcam_overlay_path)
            # Quantitative metrics for Grad-CAM
            sparsity_gc = compute_sparsity(cam)
            orig_conf_gc, masked_conf_gc, conf_drop_gc = compute_confidence_drop(model, input_tensor, pred_class, cam > 0.5, device)
            writer.writerow([img_name, 'Grad-CAM', sparsity_gc, orig_conf_gc, masked_conf_gc, conf_drop_gc])

            # Saliency
            saliency_map = saliency.attribute(input_tensor, target=pred_class).abs().squeeze().cpu().numpy()
            saliency_map = np.max(saliency_map, axis=0)  # (H, W)
            saliency_map = (saliency_map - saliency_map.min()) / (saliency_map.max() - saliency_map.min() + 1e-8)
            saliency_overlay_path = os.path.join(OUTPUT_DIR, f'{img_name}_saliency_overlay.png')
            save_overlay(orig_img_np, saliency_map, saliency_overlay_path)
            # Quantitative metrics for Saliency
            sparsity_sal = compute_sparsity(saliency_map)
            orig_conf_sal, masked_conf_sal, conf_drop_sal = compute_confidence_drop(model, input_tensor, pred_class, saliency_map > 0.5, device)
            writer.writerow([img_name, 'Saliency', sparsity_sal, orig_conf_sal, masked_conf_sal, conf_drop_sal])

            # Integrated Gradients
            ig_map = ig.attribute(input_tensor, target=pred_class, n_steps=50).abs().squeeze().detach().cpu().numpy()
            ig_map = np.max(ig_map, axis=0)
            ig_map = (ig_map - ig_map.min()) / (ig_map.max() - ig_map.min() + 1e-8)
            ig_overlay_path = os.path.join(OUTPUT_DIR, f'{img_name}_ig_overlay.png')
            save_overlay(orig_img_np, ig_map, ig_overlay_path)
            # Quantitative metrics for IG
            sparsity_ig = compute_sparsity(ig_map)
            orig_conf_ig, masked_conf_ig, conf_drop_ig = compute_confidence_drop(model, input_tensor, pred_class, ig_map > 0.5, device)
            writer.writerow([img_name, 'Integrated Gradients', sparsity_ig, orig_conf_ig, masked_conf_ig, conf_drop_ig])

            # Save side-by-side comparison
            fig, axs = plt.subplots(1, 4, figsize=(16, 4))
            axs[0].imshow(orig_img_np)
            axs[0].set_title('Original')
            axs[0].axis('off')
            axs[1].imshow(gradcam_overlay)
            axs[1].set_title('Grad-CAM')
            axs[1].axis('off')
            axs[2].imshow(orig_img_np)
            axs[2].imshow(saliency_map, cmap='hot', alpha=0.5)
            axs[2].set_title('Saliency')
            axs[2].axis('off')
            axs[3].imshow(orig_img_np)
            axs[3].imshow(ig_map, cmap='hot', alpha=0.5)
            axs[3].set_title('Integrated Gradients')
            axs[3].axis('off')
            plt.tight_layout()
            side_by_side_path = os.path.join(OUTPUT_DIR, f'{img_name}_side_by_side.png')
            plt.savefig(side_by_side_path)
            plt.close(fig)
            print(f'Saved overlays and comparison for {img_name}')

    print(f'Quantitative metrics saved to {csv_path}')
    print('\nQualitative summary:')
    print('- Grad-CAM: Tends to highlight larger, semantically meaningful regions, often corresponding to the main object.')
    print('- Saliency: Can be more pixel-focused or noisy, sometimes highlighting edges or fine details.')
    print('- Integrated Gradients: Often produces smoother, more distributed attributions, but can be less focused than Grad-CAM.')
    print('See the side-by-side images in outputs/ for visual comparison.')

if __name__ == '__main__':
    # Step 1: Download images if not present
    if not any(f.endswith('.png') for f in os.listdir(DATA_DIR)):
        download_cifar100_images()
        print('Downloaded 5 CIFAR-100 images to data/')
    else:
        print('CIFAR-100 images already present.')

    # Step 2: Load images
    images = load_images(DATA_DIR)
    print(f'Loaded {len(images)} images from {DATA_DIR}')

    # Step 3: Load model
    model = load_model()
    print('Loaded pretrained ResNet18 model.')

    # Step 4: Run XAI methods and save outputs
    run_xai_methods(model, images)
    print(f'All overlays and side-by-side comparisons saved to {OUTPUT_DIR}')
