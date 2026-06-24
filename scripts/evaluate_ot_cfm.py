#!/usr/bin/env python3
"""
Evaluation script for OT-CFM optical flow model.
"""

import os
import torch
import torch.nn as nn
import numpy as np
import yaml
import argparse
from tqdm import tqdm
from pathlib import Path

# Import our modules
from src.models.flow_matching import OpticalFlowCFM
from src.data.flying_chairs import create_flying_chairs_loaders


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Convert to object for easier access
    class Config:
        def __init__(self, **entries):
            for key, value in entries.items():
                if isinstance(value, dict):
                    setattr(self, key, Config(**value))
                else:
                    setattr(self, key, value)

    return Config(**config)


def compute_epe(pred_flow, target_flow, valid_mask=None):
    """
    Compute End-Point Error (EPE) for optical flow evaluation.

    Args:
        pred_flow: Predicted flow, shape (B, 2, H, W)
        target_flow: Ground truth flow, shape (B, 2, H, W)
        valid_mask: Optional mask for valid pixels, shape (B, 1, H, W)

    Returns:
        EPE value (average Euclidean distance)
    """
    diff = pred_flow - target_flow
    # Compute Euclidean distance for each pixel
    epe = torch.sqrt(torch.sum(diff ** 2, dim=1, keepdim=True))  # (B, 1, H, W)

    if valid_mask is not None:
        epe = epe * valid_mask
        return epe.sum() / valid_mask.sum()
    else:
        return epe.mean()


def compute_flow_metrics(pred_flow, target_flow, valid_mask=None):
    """
    Compute comprehensive optical flow evaluation metrics.

    Args:
        pred_flow: Predicted flow, shape (B, 2, H, W)
        target_flow: Ground truth flow, shape (B, 2, H, W)
        valid_mask: Optional mask for valid pixels

    Returns:
        Dictionary of metrics
    """
    # End-Point Error (EPE)
    epe = compute_epe(pred_flow, target_flow, valid_mask)

    # Pixel-wise accuracy metrics
    diff = pred_flow - target_flow
    epe_map = torch.sqrt(torch.sum(diff ** 2, dim=1))  # (B, H, W)

    # Percentage of pixels with EPE < 1, < 3, < 5
    total_pixels = epe_map.numel()

    epe_lt_1 = (epe_map < 1).sum().float() / total_pixels * 100
    epe_lt_3 = (epe_map < 3).sum().float() / total_pixels * 100
    epe_lt_5 = (epe_map < 5).sum().float() / total_pixels * 100

    # Mean flow magnitude
    flow_magnitude = torch.sqrt(torch.sum(target_flow ** 2, dim=1)).mean()

    metrics = {
        'epe': epe.item(),
        'epe_lt_1': epe_lt_1.item(),
        'epe_lt_3': epe_lt_3.item(),
        'epe_lt_5': epe_lt_5.item(),
        'flow_magnitude': flow_magnitude.item()
    }

    return metrics


def evaluate_model(model, data_loader, config, save_predictions=False):
    """
    Evaluate the model on a dataset.

    Args:
        model: Trained OT-CFM model
        data_loader: DataLoader for evaluation
        config: Configuration object
        save_predictions: Whether to save prediction samples

    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    all_metrics = []
    predictions = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(data_loader, desc="Evaluating")):
            # Move to device
            batch = {k: v.to(config.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

            frame_0 = batch['frame_0']
            frame_1 = batch['frame_1']
            flow_gt = batch['flow_gt']

            # Generate predictions
            pred_flow = model(frame_0, frame_1)

            # Compute metrics
            metrics = compute_flow_metrics(pred_flow, flow_gt)
            all_metrics.append(metrics)

            if save_predictions and batch_idx < 10:  # Save first 10 samples
                predictions.append({
                    'pred_flow': pred_flow.cpu(),
                    'gt_flow': flow_gt.cpu(),
                    'frame_0': frame_0.cpu(),
                    'frame_1': frame_1.cpu()
                })

    # Average metrics across all batches
    avg_metrics = {}
    for key in all_metrics[0].keys():
        avg_metrics[key] = np.mean([m[key] for m in all_metrics])

    # Add standard deviations
    for key in all_metrics[0].keys():
        std_key = f"{key}_std"
        avg_metrics[std_key] = np.std([m[key] for m in all_metrics])

    return avg_metrics, predictions


def print_metrics_report(metrics, model_name="OT-CFM"):
    """Print a formatted metrics report."""
    print(f"\n{'='*50}")
    print(f"{model_name} Evaluation Results")
    print(f"{'='*50}")

    print(f"End-Point Error (EPE): {metrics['epe']:.4f}")
    print(f"Pixels with EPE < 1: {metrics['epe_lt_1']:.2f}%")
    print(f"Pixels with EPE < 3: {metrics['epe_lt_3']:.2f}%")
    print(f"Pixels with EPE < 5: {metrics['epe_lt_5']:.2f}%")
    print(f"Mean Flow Magnitude: {metrics['flow_magnitude']:.2f}")

    print(f"\nDetailed metrics with std:")
    for key, value in metrics.items():
        if key.endswith('_std'):
            continue
        std_key = f"{key}_std"
        std_val = metrics.get(std_key, 0.0)
        if 'epe_lt' in key:
            print(f"  {key}: {value:.2f}% (+/- {std_val:.2f})")
        else:
            print(f"  {key}: {value:.4f} (+/- {std_val:.4f})")

    print(f"{'='*50}\n")


def main():
    parser = argparse.ArgumentParser(description='Evaluate OT-CFM Optical Flow Model')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save prediction samples for visualization')
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Set device
    config.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {config.device}")

    # Create data loader
    print("Creating evaluation data loader...")
    data_loaders = create_flying_chairs_loaders(config)
    eval_loader = data_loaders['val']  # Use validation set for evaluation

    # Load model
    print("Loading model...")
    model = OpticalFlowCFM(config).to(config.device)

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=config.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    epoch = checkpoint.get('epoch', 'unknown')
    print(f"Loaded checkpoint from epoch {epoch}")

    # Evaluate
    print("Evaluating model...")
    metrics, predictions = evaluate_model(model, eval_loader, config, args.save_predictions)

    # Print results
    print_metrics_report(metrics, "OT-CFM Model")

    # Save predictions if requested
    if args.save_predictions and predictions:
        save_dir = Path('./results/ot_cfm_predictions')
        save_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving prediction samples to {save_dir}...")
        for i, pred_dict in enumerate(predictions):
            torch.save(pred_dict, save_dir / f'sample_{i:03d}.pt')

        print(f"Saved {len(predictions)} prediction samples.")

    # Print comparison context
    print("\n" + "="*60)
    print("COMPARISON CONTEXT (approximate values for reference):")
    print("="*60)
    print("FlowNet2 (trained on FlyingChairs): EPE ≈ 2.5-3.0")
    print("PWC-Net (trained on FlyingChairs): EPE ≈ 1.5-2.0")
    print("RAFT (trained on FlyingChairs): EPE ≈ 1.0-1.5")
    print("Your OT-CFM model EPE: {:.4f}".format(metrics['epe']))
    print("="*60)

    print("\nEvaluation completed!")


if __name__ == '__main__':
    main()
