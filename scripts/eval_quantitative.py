#!/usr/bin/env python3
"""
Quantitative evaluation script for video frame interpolation.
Computes PSNR, SSIM, LPIPS, and pixel-level differences between predicted and ground truth frames.
"""
import argparse
import os
import json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.utils import save_image
from tqdm import tqdm
import yaml

from src.models.flow_matching import OpticalFlowCFM
from src.data.vimeo90k_triplet import Vimeo90KTriplet


def to_obj(d):
    if isinstance(d, dict):
        return type("Cfg", (), {k: to_obj(v) for k, v in d.items()})
    return d


def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return to_obj(cfg)


def denorm(x):
    """Denormalize from [-1, 1] to [0, 1]"""
    return torch.clamp((x * 0.5) + 0.5, 0.0, 1.0)


def psnr(pred, gt, max_val=1.0):
    """Compute PSNR between predicted and ground truth images."""
    mse = torch.mean((pred - gt) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * torch.log10(max_val ** 2 / mse)


def ssim(pred, gt, data_range=1.0):
    """Compute SSIM between predicted and ground truth images."""
    try:
        from torchmetrics.functional import structural_similarity_index_measure
        return structural_similarity_index_measure(pred, gt, data_range=data_range)
    except ImportError:
        # Fallback SSIM implementation
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        mu1 = pred.mean()
        mu2 = gt.mean()
        
        sigma1_sq = ((pred - mu1) ** 2).mean()
        sigma2_sq = ((gt - mu2) ** 2).mean()
        sigma12 = ((pred - mu1) * (gt - mu2)).mean()
        
        ssim_val = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
        return ssim_val


def lpips(pred, gt):
    """Compute LPIPS (perceptual loss) between predicted and ground truth images."""
    try:
        import lpips
        loss_fn = lpips.LPIPS(net='alex')
        # LPIPS expects images in [-1, 1] range
        pred_lpips = pred * 2 - 1
        gt_lpips = gt * 2 - 1
        return loss_fn(pred_lpips, gt_lpips).mean()
    except ImportError:
        return None


def pixel_differences(pred, gt):
    """Compute pixel-level difference metrics."""
    # Mean Absolute Error (MAE)
    mae = torch.mean(torch.abs(pred - gt)).item()
    
    # Mean Squared Error (MSE)
    mse = torch.mean((pred - gt) ** 2).item()
    
    # Root Mean Squared Error (RMSE)
    rmse = np.sqrt(mse)
    
    # Maximum absolute error
    max_error = torch.max(torch.abs(pred - gt)).item()
    
    # Per-channel errors
    mae_per_channel = torch.mean(torch.abs(pred - gt), dim=[2, 3]).squeeze(0).cpu().numpy()
    
    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'max_error': max_error,
        'mae_per_channel': mae_per_channel.tolist()
    }


def evaluate_model(model, dataset, device, max_samples=None, save_diff_vis=False, vis_dir=None):
    """Evaluate model on dataset and compute quantitative metrics."""
    model.eval()
    
    all_psnr = []
    all_ssim = []
    all_lpips = []
    all_pixel_diffs = []
    
    n_samples = len(dataset) if max_samples is None else min(max_samples, len(dataset))
    
    with torch.no_grad():
        for idx in tqdm(range(n_samples), desc="Evaluating"):
            f0, f1, f2 = dataset[idx]
            f0 = f0.unsqueeze(0).to(device)
            f1 = f1.unsqueeze(0).to(device)
            f2 = f2.unsqueeze(0).to(device)
            
            # Predict middle frame
            pred_mid = model.interpolate_frame(f0, f2)
            
            # Denormalize
            pred_dn = denorm(pred_mid)
            gt_dn = denorm(f1)
            
            # Compute metrics
            psnr_val = psnr(pred_dn, gt_dn).item()
            ssim_val = ssim(pred_dn, gt_dn).item()
            lpips_val = lpips(pred_dn, gt_dn)
            pixel_diff = pixel_differences(pred_dn, gt_dn)
            
            all_psnr.append(psnr_val)
            all_ssim.append(ssim_val)
            if lpips_val is not None:
                all_lpips.append(lpips_val.item())
            all_pixel_diffs.append(pixel_diff)
            
            # Save difference visualization if requested
            if save_diff_vis and vis_dir is not None and idx < 10:  # Save first 10
                os.makedirs(vis_dir, exist_ok=True)
                diff = torch.abs(pred_dn - gt_dn)
                diff_vis = diff.repeat(1, 3, 1, 1) if diff.shape[1] == 1 else diff
                diff_vis = torch.clamp(diff_vis * 5, 0, 1)  # Amplify for visibility
                
                # Save comparison
                comparison = torch.cat([pred_dn, gt_dn, diff_vis], dim=0)
                save_path = os.path.join(vis_dir, f"diff_{idx:04d}.png")
                save_image(comparison, save_path, nrow=3)
    
    # Aggregate results
    results = {
        'num_samples': n_samples,
        'psnr': {
            'mean': np.mean(all_psnr),
            'std': np.std(all_psnr),
            'min': np.min(all_psnr),
            'max': np.max(all_psnr),
            'median': np.median(all_psnr)
        },
        'ssim': {
            'mean': np.mean(all_ssim),
            'std': np.std(all_ssim),
            'min': np.min(all_ssim),
            'max': np.max(all_ssim),
            'median': np.median(all_ssim)
        },
        'pixel_differences': {
            'mae': {
                'mean': np.mean([d['mae'] for d in all_pixel_diffs]),
                'std': np.std([d['mae'] for d in all_pixel_diffs])
            },
            'mse': {
                'mean': np.mean([d['mse'] for d in all_pixel_diffs]),
                'std': np.std([d['mse'] for d in all_pixel_diffs])
            },
            'rmse': {
                'mean': np.mean([d['rmse'] for d in all_pixel_diffs]),
                'std': np.std([d['rmse'] for d in all_pixel_diffs])
            },
            'max_error': {
                'mean': np.mean([d['max_error'] for d in all_pixel_diffs]),
                'std': np.std([d['max_error'] for d in all_pixel_diffs])
            }
        }
    }
    
    if all_lpips:
        results['lpips'] = {
            'mean': np.mean(all_lpips),
            'std': np.std(all_lpips),
            'min': np.min(all_lpips),
            'max': np.max(all_lpips),
            'median': np.median(all_lpips)
        }
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Quantitative evaluation of interpolation model")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--data_root", required=True, help="Vimeo90K dataset root")
    parser.add_argument("--split", default="test", choices=["train", "test"], help="Dataset split")
    parser.add_argument("--output", default="quantitative_results.json", help="Output JSON file")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to evaluate")
    parser.add_argument("--save_diff_vis", action="store_true", help="Save difference visualizations")
    parser.add_argument("--vis_dir", default="./eval_vis", help="Directory for difference visualizations")
    parser.add_argument("--device", default="cuda", help="Device to use")
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    # Load config and model
    config = load_config(args.config)
    model = OpticalFlowCFM(config).to(device)
    
    # Load checkpoint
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
    
    # Load dataset
    dataset = Vimeo90KTriplet(
        root=args.data_root,
        split=args.split,
        max_samples=args.max_samples
    )
    
    print(f"Evaluating on {len(dataset)} samples...")
    
    # Evaluate
    results = evaluate_model(
        model, dataset, device, 
        max_samples=args.max_samples,
        save_diff_vis=args.save_diff_vis,
        vis_dir=args.vis_dir
    )
    
    # Print results
    print("\n" + "="*50)
    print("QUANTITATIVE EVALUATION RESULTS")
    print("="*50)
    print(f"\nNumber of samples: {results['num_samples']}")
    print(f"\nPSNR: {results['psnr']['mean']:.4f} ± {results['psnr']['std']:.4f} dB")
    print(f"      (min: {results['psnr']['min']:.4f}, max: {results['psnr']['max']:.4f}, median: {results['psnr']['median']:.4f})")
    print(f"\nSSIM: {results['ssim']['mean']:.4f} ± {results['ssim']['std']:.4f}")
    print(f"      (min: {results['ssim']['min']:.4f}, max: {results['ssim']['max']:.4f}, median: {results['ssim']['median']:.4f})")
    
    if 'lpips' in results:
        print(f"\nLPIPS: {results['lpips']['mean']:.4f} ± {results['lpips']['std']:.4f}")
        print(f"       (min: {results['lpips']['min']:.4f}, max: {results['lpips']['max']:.4f}, median: {results['lpips']['median']:.4f})")
    
    print(f"\nPixel Differences:")
    print(f"  MAE:  {results['pixel_differences']['mae']['mean']:.6f} ± {results['pixel_differences']['mae']['std']:.6f}")
    print(f"  MSE:  {results['pixel_differences']['mse']['mean']:.6f} ± {results['pixel_differences']['mse']['std']:.6f}")
    print(f"  RMSE: {results['pixel_differences']['rmse']['mean']:.6f} ± {results['pixel_differences']['rmse']['std']:.6f}")
    print(f"  Max Error: {results['pixel_differences']['max_error']['mean']:.6f} ± {results['pixel_differences']['max_error']['std']:.6f}")
    print("="*50)
    
    # Save results
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
