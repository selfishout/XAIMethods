import torch
import numpy as np
from skimage.transform import resize
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


class XAIMetrics:
    """
    Comprehensive metrics for evaluating XAI methods:
    - Faithfulness: How well the explanation reflects the model's decision process
    - Localization: How well the explanation localizes to relevant regions
    - Insertion/Deletion: How model confidence changes when adding/removing salient regions
    """
    
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        self.model.eval()
    
    def faithfulness_metrics(self, input_tensor: torch.Tensor, 
                           attribution_map: np.ndarray, 
                           pred_class: int,
                           num_steps: int = 50) -> dict:
        """
        Compute faithfulness metrics including:
        - Monotonicity: Correlation between attribution and model confidence
        - Sufficiency: How much confidence is retained when using top-k attributions
        - Necessity: How much confidence drops when removing top-k attributions
        """
        # Sort pixels by attribution value
        flat_attributions = attribution_map.flatten()
        sorted_indices = np.argsort(flat_attributions)[::-1]  # Descending order
        
        # Convert to 2D indices
        h, w = attribution_map.shape
        sorted_indices_2d = np.unravel_index(sorted_indices, (h, w))
        
        # Compute metrics
        confidences = []
        pixel_counts = []
        
        for step in tqdm(range(0, len(sorted_indices), max(1, len(sorted_indices) // num_steps)), 
                         desc="Computing Faithfulness Metrics"):
            # Create mask for top-k pixels
            mask = np.zeros_like(attribution_map)
            top_k_indices = (sorted_indices_2d[0][:step+1], sorted_indices_2d[1][:step+1])
            mask[top_k_indices] = 1
            
            # Apply mask to input
            masked_input = self._apply_mask(input_tensor, mask)
            
            # Get confidence
            with torch.no_grad():
                output = self.model(masked_input)
                confidence = torch.softmax(output, dim=1)[0, pred_class].item()
            
            confidences.append(confidence)
            pixel_counts.append(step + 1)
        
        # Compute monotonicity (Spearman correlation)
        monotonicity = spearmanr(pixel_counts, confidences)[0]
        
        # Compute sufficiency (confidence with top 20% pixels)
        top_20_percent = int(0.2 * len(sorted_indices))
        sufficiency_mask = np.zeros_like(attribution_map)
        top_20_indices = (sorted_indices_2d[0][:top_20_percent], sorted_indices_2d[1][:top_20_percent])
        sufficiency_mask[top_20_indices] = 1
        sufficiency_input = self._apply_mask(input_tensor, sufficiency_mask)
        with torch.no_grad():
            sufficiency_output = self.model(sufficiency_input)
            sufficiency = torch.softmax(sufficiency_output, dim=1)[0, pred_class].item()
        
        # Compute necessity (confidence drop when removing top 20% pixels)
        necessity_mask = np.ones_like(attribution_map)
        necessity_mask[top_20_indices] = 0
        necessity_input = self._apply_mask(input_tensor, necessity_mask)
        with torch.no_grad():
            necessity_output = self.model(necessity_input)
            necessity = torch.softmax(necessity_output, dim=1)[0, pred_class].item()
        
        original_confidence = torch.softmax(self.model(input_tensor), dim=1)[0, pred_class].item()
        
        return {
            'monotonicity': monotonicity,
            'sufficiency': sufficiency / original_confidence if original_confidence > 0 else 0,
            'necessity': (original_confidence - necessity) / original_confidence if original_confidence > 0 else 0,
            'original_confidence': original_confidence
        }
    
    def localization_metrics(self, attribution_map: np.ndarray, 
                           ground_truth_mask: Optional[np.ndarray] = None,
                           bounding_box: Optional[Tuple[int, int, int, int]] = None) -> dict:
        """
        Compute localization metrics:
        - Pointing Game: Whether the maximum attribution point is within the target region
        - Intersection over Union (IoU): Overlap between attribution and ground truth
        - Attribution Mass: Fraction of total attribution within target region
        """
        if ground_truth_mask is None and bounding_box is None:
            # Use center region as proxy for localization
            h, w = attribution_map.shape
            center_h, center_w = h // 2, w // 2
            region_size = min(h, w) // 4
            ground_truth_mask = np.zeros_like(attribution_map)
            ground_truth_mask[center_h-region_size:center_h+region_size, 
                            center_w-region_size:center_w+region_size] = 1
        
        # Find maximum attribution point
        max_idx = np.unravel_index(np.argmax(attribution_map), attribution_map.shape)
        pointing_game = bool(ground_truth_mask[max_idx] > 0)
        
        # Compute IoU
        attribution_binary = attribution_map > np.percentile(attribution_map, 80)
        intersection = np.logical_and(attribution_binary, ground_truth_mask).sum()
        union = np.logical_or(attribution_binary, ground_truth_mask).sum()
        iou = intersection / union if union > 0 else 0
        
        # Compute attribution mass
        total_attribution = attribution_map.sum()
        region_attribution = (attribution_map * ground_truth_mask).sum()
        attribution_mass = region_attribution / total_attribution if total_attribution > 0 else 0
        
        return {
            'pointing_game': pointing_game,
            'iou': iou,
            'attribution_mass': attribution_mass
        }
    
    def insertion_deletion_metrics(self, input_tensor: torch.Tensor,
                                 attribution_map: np.ndarray,
                                 pred_class: int,
                                 num_steps: int = 50) -> dict:
        """
        Compute insertion and deletion metrics:
        - Insertion: How confidence increases when adding most salient pixels
        - Deletion: How confidence decreases when removing most salient pixels
        """
        # Sort pixels by attribution value
        flat_attributions = attribution_map.flatten()
        sorted_indices = np.argsort(flat_attributions)[::-1]  # Descending order
        
        # Convert to 2D indices
        h, w = attribution_map.shape
        sorted_indices_2d = np.unravel_index(sorted_indices, (h, w))
        
        # Deletion curve
        deletion_confidences = []
        deletion_steps = []
        
        # Start with full image
        current_input = input_tensor.clone()
        original_confidence = torch.softmax(self.model(current_input), dim=1)[0, pred_class].item()
        
        for step in tqdm(range(0, len(sorted_indices), max(1, len(sorted_indices) // num_steps)), 
                         desc="Computing Insertion/Deletion Metrics"):
            # Remove top-k pixels (set to zero)
            mask = np.ones_like(attribution_map)
            top_k_indices = (sorted_indices_2d[0][:step+1], sorted_indices_2d[1][:step+1])
            mask[top_k_indices] = 0
            
            masked_input = self._apply_mask(input_tensor, mask)
            
            with torch.no_grad():
                output = self.model(masked_input)
                confidence = torch.softmax(output, dim=1)[0, pred_class].item()
            
            deletion_confidences.append(confidence)
            deletion_steps.append(step / len(sorted_indices))
        
        # Insertion curve
        insertion_confidences = []
        insertion_steps = []
        
        # Start with zero image
        zero_input = torch.zeros_like(input_tensor)
        
        for step in tqdm(range(0, len(sorted_indices), max(1, len(sorted_indices) // num_steps)), 
                         desc="Computing Insertion/Deletion Metrics"):
            # Add top-k pixels
            mask = np.zeros_like(attribution_map)
            top_k_indices = (sorted_indices_2d[0][:step+1], sorted_indices_2d[1][:step+1])
            mask[top_k_indices] = 1
            
            masked_input = self._apply_mask(input_tensor, mask)
            
            with torch.no_grad():
                output = self.model(masked_input)
                confidence = torch.softmax(output, dim=1)[0, pred_class].item()
            
            insertion_confidences.append(confidence)
            insertion_steps.append(step / len(sorted_indices))
        
        # Compute AUC for both curves
        deletion_auc = np.trapz(deletion_confidences, deletion_steps)
        insertion_auc = np.trapz(insertion_confidences, insertion_steps)
        
        # Normalize AUCs (perfect deletion AUC = 0, perfect insertion AUC = original_confidence)
        normalized_deletion_auc = deletion_auc / original_confidence if original_confidence > 0 else 0
        normalized_insertion_auc = insertion_auc / original_confidence if original_confidence > 0 else 0
        
        return {
            'deletion_auc': normalized_deletion_auc,
            'insertion_auc': normalized_insertion_auc,
            'deletion_curve': (deletion_steps, deletion_confidences),
            'insertion_curve': (insertion_steps, insertion_confidences),
            'original_confidence': original_confidence
        }
    
    def _apply_mask(self, input_tensor: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
        """Apply mask to input tensor"""
        # Resize mask to match input tensor spatial dimensions
        if mask.shape != input_tensor.shape[-2:]:
            mask = resize(mask, input_tensor.shape[-2:], order=1, mode='reflect', anti_aliasing=True)
        
        # Apply mask to each channel
        masked_input = input_tensor.clone()
        for c in range(input_tensor.shape[1]):
            masked_input[0, c] = masked_input[0, c] * torch.from_numpy(mask).to(self.device)
        
        return masked_input
    
    def compute_all_metrics(self, input_tensor: torch.Tensor,
                           attribution_map: np.ndarray,
                           pred_class: int,
                           ground_truth_mask: Optional[np.ndarray] = None) -> dict:
        """Compute all metrics for a given attribution map"""
        faithfulness = self.faithfulness_metrics(input_tensor, attribution_map, pred_class)
        localization = self.localization_metrics(attribution_map, ground_truth_mask)
        insertion_deletion = self.insertion_deletion_metrics(input_tensor, attribution_map, pred_class)
        
        return {
            'faithfulness': faithfulness,
            'localization': localization,
            'insertion_deletion': insertion_deletion
        }
    
    def plot_insertion_deletion_curves(self, insertion_deletion_metrics: dict, 
                                     method_name: str, save_path: Optional[str] = None):
        """Plot insertion and deletion curves"""
        deletion_steps, deletion_confidences = insertion_deletion_metrics['deletion_curve']
        insertion_steps, insertion_confidences = insertion_deletion_metrics['insertion_curve']
        original_confidence = insertion_deletion_metrics['original_confidence']
        
        plt.figure(figsize=(10, 6))
        plt.plot(deletion_steps, deletion_confidences, 'r-', label='Deletion', linewidth=2)
        plt.plot(insertion_steps, insertion_confidences, 'b-', label='Insertion', linewidth=2)
        plt.axhline(y=original_confidence, color='g', linestyle='--', label='Original Confidence')
        plt.xlabel('Fraction of Pixels')
        plt.ylabel('Model Confidence')
        plt.title(f'{method_name} - Insertion/Deletion Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show() 