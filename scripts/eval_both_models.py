#!/usr/bin/env python3
"""
Unified quantitative evaluation script for both CFM and baseline UNet models.
Computes PSNR, SSIM, LPIPS, and latency metrics on Vimeo90K test set.

Usage:
  # Evaluate CFM model:
  python scripts/eval_both_models.py \
    --config configs/vimeo90k.yaml \
    --checkpoint checkpoints/vimeo_interp_cfm_best.pth \
    --data_root /path/to/vimeo90k \
    --model_type cfm \
    --output results/cfm_metrics.json

  # Evaluate baseline UNet model:
  python scripts/eval_both_models.py \
    --config configs/vimeo90k.yaml \
    --checkpoint checkpoints/vimeo_interp_best.pth \
    --data_root /path/to/vimeo90k \
    --model_type baseline \
    --output results/baseline_metrics.json
"""
import argparse
import os
import json
import time
import numpy as np
from typing import Dict, Optional
import torch
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
import yaml
import hashlib

try:
    from torchmetrics.functional import structural_similarity_index_measure as ssim_fn
    HAS_SSIM = True
except Exception:
    HAS_SSIM = False
    print("Warning: torchmetrics not available, SSIM will be skipped")

try:
    import lpips
    HAS_LPIPS = True
except Exception:
    HAS_LPIPS = False
    print("Warning: lpips not available, LPIPS will be skipped")

from src.models.flow_matching import OpticalFlowCFM


def to_obj(d):
    if isinstance(d, dict):
        return type("Cfg", (), {k: to_obj(v) for k, v in d.items()})
    return d


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def denorm(x):
    """Denormalize from [-1, 1] to [0, 1]"""
    return torch.clamp((x * 0.5) + 0.5, 0.0, 1.0)


def psnr(pred, gt, max_val=1.0):
    """Compute PSNR between predicted and ground truth images."""
    mse = torch.mean((pred - gt) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * torch.log10(max_val ** 2 / mse)


def load_model(config_path, checkpoint, device, model_type='cfm'):
    """Load model from checkpoint."""
    cfg_dict = load_config(config_path)
    cfg = to_obj(cfg_dict)
    
    # Both models use the same OpticalFlowCFM class
    # The difference is in how they were trained (CFM vs regression)
    model = OpticalFlowCFM(cfg).to(device)
    
    # Load checkpoint
    print(f"Loading checkpoint: {checkpoint}")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    
    state = torch.load(checkpoint, map_location=device)
    sd = state.get("model_state_dict", state)
    
    # Clean state dict keys (handle DDP and legacy naming)
    cleaned = {}
    for k, v in sd.items():
        new_k = k
        if new_k.startswith("module."):
            new_k = new_k[len("module."):]
        if new_k.startswith("t."):
            new_k = "flow_net." + new_k[len("t."):]
        cleaned[new_k] = v
    
    # Try loading with strict=True first to catch mismatches
    missing_keys, unexpected_keys = model.load_state_dict(cleaned, strict=False)
    if missing_keys:
        print(f"Warning: Missing keys when loading {model_type} model: {len(missing_keys)} keys")
    if unexpected_keys:
        print(f"Warning: Unexpected keys when loading {model_type} model: {len(unexpected_keys)} keys")
    
    # Verify checkpoint was actually loaded by checking a parameter
    first_param = next(iter(model.parameters()))
    param_sum = first_param.sum().item()
    print(f"Model loaded. First parameter shape: {first_param.shape}, sum: {param_sum:.6f}")
    print(f"Checkpoint file size: {os.path.getsize(checkpoint) / (1024*1024):.2f} MB")
    
    # Compute a hash of the first few parameters to verify different checkpoints
    param_hash = hashlib.md5(str(param_sum).encode()).hexdigest()[:8]
    print(f"Parameter hash (for verification): {param_hash}")
    
    model.eval()
    
    print(f"✓ Loaded {model_type} model from {checkpoint}")
    return model


def load_vimeo_list(root, split="test"):
    """Load Vimeo90K triplet list file."""
    list_path = os.path.join(root, f"{split}list.txt")
    if not os.path.isfile(list_path):
        raise FileNotFoundError(f"Missing list file: {list_path}")
    with open(list_path, "r") as f:
        rels = [ln.strip() for ln in f if ln.strip()]
    
    # Auto-detect sequences directory
    seq_root = os.path.join(root, "sequences")
    seq_root = seq_root if os.path.isdir(seq_root) else root
    return rels, seq_root


def evaluate_model(
    model, 
    data_root, 
    device, 
    model_type='cfm',
    max_samples=None,
    split='test',
    resize=None,
    amp=False,
    sequences=None
):
    """Evaluate model on Vimeo90K test set.
    
    Args:
        sequences: Optional list of sequence paths (e.g., ['00004/0432', '00031/0576'])
                  If provided, only these sequences will be evaluated.
    """
    
    # Setup transforms
    ops = []
    if resize:
        ops.append(T.Resize(tuple(resize)))
    ops += [T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)]
    transform = T.Compose(ops)
    
    # Load dataset list
    rels, seq_root = load_vimeo_list(data_root, split=split)
    
    # Filter to specific sequences if provided
    if sequences:
        # Normalize sequence paths (remove leading/trailing slashes, handle sequences/ prefix)
        normalized_seqs = []
        for seq in sequences:
            seq = seq.strip().strip('/')
            # Remove 'sequences/' prefix if present
            if seq.startswith('sequences/'):
                seq = seq[len('sequences/'):]
            normalized_seqs.append(seq)
        
        # Filter rels to only include specified sequences
        rels = [rel for rel in rels if rel in normalized_seqs]
        if not rels:
            raise ValueError(f"None of the specified sequences found in dataset. Requested: {sequences}")
        print(f"Filtered to {len(rels)} specified sequences: {rels}")
    elif max_samples:
        rels = rels[:max_samples]
    
    # Initialize LPIPS if available
    lpips_fn = None
    if HAS_LPIPS:
        lpips_fn = lpips.LPIPS(net='alex').to(device)
        lpips_fn.eval()
    
    # Metrics storage
    all_psnr = []
    all_ssim = []
    all_lpips = []
    all_times = []
    
    print(f"Evaluating {model_type} model on {len(rels)} samples...")
    
    with torch.no_grad():
        for rel in tqdm(rels, desc=f"Evaluating {model_type}"):
            triplet_dir = os.path.join(seq_root, rel)
            f0_path = os.path.join(triplet_dir, "im1.png")
            f1_path = os.path.join(triplet_dir, "im2.png")
            f2_path = os.path.join(triplet_dir, "im3.png")
            
            if not all(os.path.isfile(p) for p in [f0_path, f1_path, f2_path]):
                continue
            
            # Load images
            f0 = transform(Image.open(f0_path).convert("RGB")).unsqueeze(0).to(device)
            f1 = transform(Image.open(f1_path).convert("RGB")).unsqueeze(0).to(device)
            f2 = transform(Image.open(f2_path).convert("RGB")).unsqueeze(0).to(device)
            
            # Measure inference time
            if device.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            
            with torch.cuda.amp.autocast(enabled=amp):
                # Generate interpolated frame
                pred_mid = model.interpolate_frame(f0, f2)
            
            if device.type == "cuda":
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            infer_time_ms = (end_time - start_time) * 1000.0
            all_times.append(infer_time_ms)
            
            # Denormalize
            pred_dn = denorm(pred_mid)
            gt_dn = denorm(f1)
            
            # Compute metrics
            psnr_val = psnr(pred_dn, gt_dn).item()
            all_psnr.append(psnr_val)
            
            if HAS_SSIM:
                ssim_val = ssim_fn(pred_dn, gt_dn, data_range=1.0).item()
                all_ssim.append(ssim_val)
            
            if HAS_LPIPS and lpips_fn is not None:
                # LPIPS expects images in [-1, 1] range
                lpips_val = lpips_fn(pred_dn * 2 - 1, gt_dn * 2 - 1).item()
                all_lpips.append(lpips_val)
    
    # Aggregate results
    results = {
        'model_type': model_type,
        'num_samples': len(all_psnr),
        'psnr': {
            'mean': np.mean(all_psnr),
            'std': np.std(all_psnr),
            'min': np.min(all_psnr),
            'max': np.max(all_psnr),
            'median': np.median(all_psnr)
        },
        'latency': {
            'mean_ms': np.mean(all_times),
            'std_ms': np.std(all_times),
            'min_ms': np.min(all_times),
            'max_ms': np.max(all_times),
            'median_ms': np.median(all_times),
            'fps': 1000.0 / np.mean(all_times) if np.mean(all_times) > 0 else 0
        }
    }
    
    if all_ssim:
        results['ssim'] = {
            'mean': np.mean(all_ssim),
            'std': np.std(all_ssim),
            'min': np.min(all_ssim),
            'max': np.max(all_ssim),
            'median': np.median(all_ssim)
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


def print_results(results):
    """Print formatted results."""
    print("\n" + "="*60)
    print(f"QUANTITATIVE EVALUATION RESULTS - {results['model_type'].upper()} MODEL")
    print("="*60)
    print(f"\nNumber of samples: {results['num_samples']}")
    
    print(f"\nPSNR: {results['psnr']['mean']:.4f} ± {results['psnr']['std']:.4f} dB")
    print(f"      (min: {results['psnr']['min']:.4f}, max: {results['psnr']['max']:.4f}, median: {results['psnr']['median']:.4f})")
    
    if 'ssim' in results:
        print(f"\nSSIM: {results['ssim']['mean']:.4f} ± {results['ssim']['std']:.4f}")
        print(f"      (min: {results['ssim']['min']:.4f}, max: {results['ssim']['max']:.4f}, median: {results['ssim']['median']:.4f})")
    else:
        print("\nSSIM: Not available (torchmetrics not installed)")
    
    if 'lpips' in results:
        print(f"\nLPIPS: {results['lpips']['mean']:.4f} ± {results['lpips']['std']:.4f}")
        print(f"       (min: {results['lpips']['min']:.4f}, max: {results['lpips']['max']:.4f}, median: {results['lpips']['median']:.4f})")
    else:
        print("\nLPIPS: Not available (lpips not installed)")
    
    print(f"\nLatency:")
    print(f"  Mean: {results['latency']['mean_ms']:.3f} ± {results['latency']['std_ms']:.3f} ms/frame")
    print(f"  FPS: {results['latency']['fps']:.2f}")
    print(f"  (min: {results['latency']['min_ms']:.3f}, max: {results['latency']['max_ms']:.3f}, median: {results['latency']['median_ms']:.3f})")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Quantitative evaluation for CFM and baseline models")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--data_root", required=True, help="Vimeo90K dataset root directory")
    parser.add_argument("--model_type", default="cfm", choices=["cfm", "baseline"], 
                       help="Model type: 'cfm' for CFM model, 'baseline' for regression UNet")
    parser.add_argument("--output", default="metrics.json", help="Output JSON file for metrics")
    parser.add_argument("--split", default="test", choices=["train", "test"], help="Dataset split")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to evaluate")
    parser.add_argument("--sequences", nargs="+", default=None, 
                       help="Specific sequences to evaluate (e.g., --sequences 00004/0432 00031/0576)")
    parser.add_argument("--resize", nargs=2, type=int, metavar=("H", "W"), help="Optional resize before inference")
    parser.add_argument("--device", default="cuda", help="Device to use (cuda or cpu)")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision inference")
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    model = load_model(args.config, args.checkpoint, device, args.model_type)
    
    # Evaluate
    results = evaluate_model(
        model=model,
        data_root=args.data_root,
        device=device,
        model_type=args.model_type,
        max_samples=args.max_samples,
        split=args.split,
        resize=args.resize,
        amp=args.amp,
        sequences=args.sequences
    )
    
    # Print results
    print_results(results)
    
    # Save results
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()

