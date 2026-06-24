#!/usr/bin/env python3
"""
Diagnostic script to check flow quality and identify issues.
"""
import torch
import yaml
from PIL import Image
import torchvision.transforms as T
import numpy as np
import matplotlib.pyplot as plt

from src.utils.flow_estimator import create_flow_estimator
from src.data.vimeo90k_triplet import Vimeo90KTriplet


def to_obj(d):
    if isinstance(d, dict):
        return type("Cfg", (), {k: to_obj(v) for k, v in d.items()})
    return d


def visualize_flow(flow, save_path):
    """Visualize flow field."""
    u, v = flow[0, 0].cpu().numpy(), flow[0, 1].cpu().numpy()
    mag = np.sqrt(u**2 + v**2)
    ang = np.arctan2(v, u)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Magnitude
    im1 = axes[0].imshow(mag, cmap='hot')
    axes[0].set_title(f'Flow Magnitude (max={mag.max():.2f}, mean={mag.mean():.2f})')
    plt.colorbar(im1, ax=axes[0])
    
    # Angle
    im2 = axes[1].imshow(ang, cmap='hsv')
    axes[1].set_title('Flow Direction')
    plt.colorbar(im2, ax=axes[1])
    
    # Histogram
    axes[2].hist(mag.flatten(), bins=50)
    axes[2].set_title('Flow Magnitude Distribution')
    axes[2].set_xlabel('Magnitude')
    axes[2].set_ylabel('Count')
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved flow visualization to {save_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vimeo90k.yaml")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output", default="flow_diagnostic.png")
    parser.add_argument("--checkpoint", default=None, help="Optional: path to trained model checkpoint (e.g., checkpoints/vimeo_interp_cfm_best_100.pth)")
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    cfg_obj = to_obj(config)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load a sample
    dataset = Vimeo90KTriplet(root=args.data_root, split="train")
    f0, f1, f2 = dataset[0]
    f0 = f0.unsqueeze(0).to(device)
    f2 = f2.unsqueeze(0).to(device)
    
    # Check flow estimator
    estimator, estimator_type = create_flow_estimator(cfg_obj, device=device)
    print(f"Flow estimator type: {estimator_type}")
    
    print("=" * 60)
    print("1. Pseudo-GT Flow Estimator Analysis")
    print("=" * 60)
    print("Computing pseudo-GT flow...")
    with torch.no_grad():
        u_gt = estimator(f0, f2)
    
    print(f"\nFlow Statistics:")
    print(f"  Shape: {u_gt.shape}")
    print(f"  Min: {u_gt.min().item():.4f}")
    print(f"  Max: {u_gt.max().item():.4f}")
    print(f"  Mean: {u_gt.mean().item():.4f}")
    print(f"  Std: {u_gt.std().item():.4f}")
    
    # Magnitude stats
    mag = torch.sqrt(u_gt[:, 0]**2 + u_gt[:, 1]**2)
    print(f"\nFlow Magnitude:")
    print(f"  Min: {mag.min().item():.4f}")
    print(f"  Max: {mag.max().item():.4f}")
    print(f"  Mean: {mag.mean().item():.4f}")
    print(f"  Median: {mag.median().item():.4f}")
    print(f"  P95: {torch.quantile(mag, 0.95).item():.4f}")
    print(f"  P99: {torch.quantile(mag, 0.99).item():.4f}")
    
    # Check for extreme values
    extreme = (mag > 20).sum().item()
    print(f"\nExtreme values (>20 pixels): {extreme} pixels ({100*extreme/mag.numel():.2f}%)")
    
    # Visualize estimator flow
    estimator_output = args.output.replace('.png', '_estimator.png')
    visualize_flow(u_gt, estimator_output)
    
    print("\nEstimator Diagnosis:")
    if mag.max() > 50:
        print("  ⚠️  Flow magnitude too large - may cause warping artifacts")
    if mag.mean() > 10:
        print("  ⚠️  Average flow magnitude high - may indicate noisy estimator")
    if extreme > mag.numel() * 0.1:
        print("  ⚠️  Many extreme flow values - estimator may be too noisy")
    if u_gt.std() > 20:
        print("  ⚠️  High flow variance - estimator producing noisy flow")
    if mag.mean() < 0.5:
        print("  ⚠️  Flow magnitude very low - estimator may be too weak")
    
    # Check trained model if checkpoint provided
    if args.checkpoint:
        print("\n" + "=" * 60)
        print("2. Trained Model Flow Analysis")
        print("=" * 60)
        from src.models.flow_matching import OpticalFlowCFM
        
        print(f"Loading checkpoint: {args.checkpoint}")
        model = OpticalFlowCFM(config).to(device)
        state = torch.load(args.checkpoint, map_location=device)
        sd = state.get("model_state_dict", state)
        cleaned = {}
        for k, v in sd.items():
            new_k = k
            if new_k.startswith("module."):
                new_k = new_k[len("module."):]
            if new_k.startswith("t."):
                new_k = "flow_net." + new_k[len("t."):]
            cleaned[new_k] = v
        model.load_state_dict(cleaned, strict=True)
        model.eval()
        
        print("Computing model flow...")
        with torch.no_grad():
            u_pred = model(f0, f2)
        
        print(f"\nModel Flow Statistics:")
        print(f"  Shape: {u_pred.shape}")
        print(f"  Min: {u_pred.min().item():.4f}")
        print(f"  Max: {u_pred.max().item():.4f}")
        print(f"  Mean: {u_pred.mean().item():.4f}")
        print(f"  Std: {u_pred.std().item():.4f}")
        
        # Magnitude stats
        mag_pred = torch.sqrt(u_pred[:, 0]**2 + u_pred[:, 1]**2)
        print(f"\nModel Flow Magnitude:")
        print(f"  Min: {mag_pred.min().item():.4f}")
        print(f"  Max: {mag_pred.max().item():.4f}")
        print(f"  Mean: {mag_pred.mean().item():.4f}")
        print(f"  Median: {mag_pred.median().item():.4f}")
        print(f"  P95: {torch.quantile(mag_pred, 0.95).item():.4f}")
        print(f"  P99: {torch.quantile(mag_pred, 0.99).item():.4f}")
        
        # Compare with estimator
        print(f"\nComparison (Model vs Estimator):")
        print(f"  Mean magnitude: {mag_pred.mean().item():.4f} vs {mag.mean().item():.4f}")
        print(f"  Max magnitude: {mag_pred.max().item():.4f} vs {mag.max().item():.4f}")
        
        # Check for near-zero flow
        near_zero = (mag_pred < 0.1).sum().item()
        print(f"  Near-zero flow (<0.1): {near_zero} pixels ({100*near_zero/mag_pred.numel():.2f}%)")
        
        # Visualize model flow
        model_output = args.output.replace('.png', '_model.png')
        visualize_flow(u_pred, model_output)
        
        print("\nModel Diagnosis:")
        if mag_pred.mean() < 0.1:
            print("  ❌ CRITICAL: Model producing near-zero flow - model learned to cancel noise!")
        if mag_pred.max() < 1.0:
            print("  ⚠️  Flow magnitude very low - model may not be learning meaningful flow")
        if near_zero > mag_pred.numel() * 0.9:
            print("  ❌ CRITICAL: >90% of flow is near-zero - training likely failed")
        if mag_pred.max() > 50:
            print("  ⚠️  Flow magnitude too large - may cause warping artifacts")
        
        print(f"\nVisualizations saved:")
        print(f"  Estimator: {estimator_output}")
        print(f"  Model: {model_output}")


if __name__ == "__main__":
    main()
