#!/usr/bin/env python3
"""
Compare two images pixel-by-pixel and compute quantitative metrics.

Usage:
  python scripts/compare_images.py \
    --predicted /path/to/predicted.png \
    --ground_truth /path/to/gt.png \
    --output_dir results/comparisons \
    --name comparison_name
"""
import argparse
import os
import json
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T
from torchvision.utils import save_image

# Try to import optional metrics
try:
    from torchmetrics.functional import structural_similarity_index_measure as ssim_fn
    HAS_SSIM = True
except ImportError:
    HAS_SSIM = False
    print("Warning: torchmetrics not available, SSIM will be skipped")

try:
    import lpips
    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False
    print("Warning: lpips not available, LPIPS will be skipped")


def denorm(x):
    """Denormalize from [-1, 1] to [0, 1]."""
    return torch.clamp((x * 0.5) + 0.5, 0.0, 1.0)


def psnr(pred, target, eps=1e-8):
    """Compute PSNR between two images."""
    mse = torch.mean((pred - target) ** 2)
    return 10 * torch.log10(1.0 / (mse + eps))


def pixel_differences(pred, target):
    """Compute pixel-level difference metrics."""
    diff = torch.abs(pred - target)
    
    mae = torch.mean(diff).item()
    mse = torch.mean(diff ** 2).item()
    rmse = torch.sqrt(torch.tensor(mse)).item()
    max_error = torch.max(diff).item()
    
    # Per-channel errors
    if pred.shape[0] == 3:  # RGB
        mae_per_channel = [torch.mean(diff[i]).item() for i in range(3)]
        mse_per_channel = [torch.mean(diff[i] ** 2).item() for i in range(3)]
    else:
        mae_per_channel = None
        mse_per_channel = None
    
    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'max_error': max_error,
        'mae_per_channel': mae_per_channel,
        'mse_per_channel': mse_per_channel
    }


def create_difference_visualization(pred, gt, output_path):
    """Create visualizations of the difference between images."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    
    # Compute absolute difference
    diff = torch.abs(pred - gt)
    
    # Normalize difference for visualization (scale to [0, 1])
    diff_norm = diff / (diff.max() + 1e-8)
    
    # Create side-by-side comparison
    # Row 1: Predicted, Ground Truth, Difference (grayscale)
    # Row 2: Difference (colored heatmap)
    
    # Convert to RGB if needed
    if pred.shape[0] == 1:
        pred = pred.repeat(3, 1, 1)
        gt = gt.repeat(3, 1, 1)
        diff_norm = diff_norm.repeat(3, 1, 1)
    
    # Stack images
    comparison = torch.cat([
        torch.cat([pred, gt, diff_norm], dim=2),  # Row 1
    ], dim=1)
    
    save_image(comparison, output_path, nrow=3)
    print(f"Saved comparison visualization to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare two images pixel-by-pixel")
    parser.add_argument("--predicted", required=True, help="Path to predicted image")
    parser.add_argument("--ground_truth", required=True, help="Path to ground truth image")
    parser.add_argument("--output_dir", default="results/comparisons", help="Output directory")
    parser.add_argument("--name", default="comparison", help="Name for output files")
    parser.add_argument("--save_visualization", action="store_true", help="Save difference visualization")
    parser.add_argument("--device", default="cuda", help="Device to use (cuda or cpu)")
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    # Load images
    print(f"Loading predicted image: {args.predicted}")
    if not os.path.exists(args.predicted):
        raise FileNotFoundError(f"Predicted image not found: {args.predicted}")
    pred_img = Image.open(args.predicted).convert("RGB")
    
    print(f"Loading ground truth image: {args.ground_truth}")
    if not os.path.exists(args.ground_truth):
        raise FileNotFoundError(f"Ground truth image not found: {args.ground_truth}")
    gt_img = Image.open(args.ground_truth).convert("RGB")
    
    # Resize if dimensions don't match
    if pred_img.size != gt_img.size:
        print(f"Warning: Image sizes don't match. Predicted: {pred_img.size}, GT: {gt_img.size}")
        print("Resizing predicted image to match GT...")
        pred_img = pred_img.resize(gt_img.size, Image.LANCZOS)
    
    # Convert to tensors [0, 1]
    transform = T.Compose([T.ToTensor()])
    pred_tensor = transform(pred_img).to(device)
    gt_tensor = transform(gt_img).to(device)
    
    print(f"Image dimensions: {pred_tensor.shape}")
    
    # Compute metrics
    print("\nComputing metrics...")
    
    # PSNR
    psnr_val = psnr(pred_tensor, gt_tensor).item()
    print(f"PSNR: {psnr_val:.4f} dB")
    
    # SSIM
    ssim_val = None
    if HAS_SSIM:
        ssim_val = ssim_fn(pred_tensor.unsqueeze(0), gt_tensor.unsqueeze(0), data_range=1.0).item()
        print(f"SSIM: {ssim_val:.4f}")
    
    # LPIPS
    lpips_val = None
    if HAS_LPIPS:
        lpips_model = lpips.LPIPS(net='alex').to(device)
        lpips_model.eval()
        # LPIPS expects images in [-1, 1] range
        pred_lpips = pred_tensor * 2 - 1
        gt_lpips = gt_tensor * 2 - 1
        with torch.no_grad():
            lpips_val = lpips_model(pred_lpips.unsqueeze(0), gt_lpips.unsqueeze(0)).item()
        print(f"LPIPS: {lpips_val:.4f}")
    
    # Pixel differences
    pixel_metrics = pixel_differences(pred_tensor, gt_tensor)
    print(f"\nPixel-level differences:")
    print(f"  MAE (Mean Absolute Error): {pixel_metrics['mae']:.6f}")
    print(f"  MSE (Mean Squared Error): {pixel_metrics['mse']:.6f}")
    print(f"  RMSE (Root Mean Squared Error): {pixel_metrics['rmse']:.6f}")
    print(f"  Max Error: {pixel_metrics['max_error']:.6f}")
    
    if pixel_metrics['mae_per_channel']:
        print(f"\nPer-channel MAE:")
        print(f"  Red:   {pixel_metrics['mae_per_channel'][0]:.6f}")
        print(f"  Green: {pixel_metrics['mae_per_channel'][1]:.6f}")
        print(f"  Blue:  {pixel_metrics['mae_per_channel'][2]:.6f}")
    
    # Compile results
    results = {
        'predicted_image': args.predicted,
        'ground_truth_image': args.ground_truth,
        'psnr': psnr_val,
        'pixel_differences': pixel_metrics
    }
    
    if ssim_val is not None:
        results['ssim'] = ssim_val
    
    if lpips_val is not None:
        results['lpips'] = lpips_val
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    output_json = os.path.join(args.output_dir, f"{args.name}_metrics.json")
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_json}")
    
    # Save visualization if requested
    if args.save_visualization:
        vis_path = os.path.join(args.output_dir, f"{args.name}_comparison.png")
        create_difference_visualization(pred_tensor, gt_tensor, vis_path)
    
    print("\n" + "="*60)
    print("Comparison complete!")
    print("="*60)


if __name__ == "__main__":
    main()

