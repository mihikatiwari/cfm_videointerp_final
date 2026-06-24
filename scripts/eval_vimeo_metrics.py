#!/usr/bin/env python3
"""
Evaluate interpolation quality (PSNR/SSIM/LPIPS) and latency on Vimeo90K triplet test split.

Requirements:
  - torch, torchvision
  - Optional: torchmetrics (for SSIM) and lpips (for LPIPS). If missing, SSIM/LPIPS are skipped.

Usage (OT-CFM):
  python scripts/eval_vimeo_metrics.py \
    --config configs/vimeo90k.yaml \
    --checkpoint checkpoints/vimeo_interp_best.pth \
    --root /scratch/gpfs/as0714/vimeo90k/vimeo_triplet/subset_10k_strat \
    --output metrics_otcfm.json \
    --device cuda
"""
import argparse
import os
import json
import time
from typing import Dict, Optional

import torch
from PIL import Image
import torchvision.transforms as T

try:
    from torchmetrics.functional import structural_similarity_index_measure as ssim_fn
    HAS_SSIM = True
except Exception:
    HAS_SSIM = False

try:
    import lpips
    HAS_LPIPS = True
except Exception:
    HAS_LPIPS = False

from src.models.flow_matching import OpticalFlowCFM
import yaml


def to_obj(d):
    if isinstance(d, dict):
        return type("Cfg", (), {k: to_obj(v) for k, v in d.items()})
    return d


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_model(config_path, checkpoint, device):
    cfg = to_obj(load_config(config_path))
    model = OpticalFlowCFM(cfg).to(device)
    state = torch.load(checkpoint, map_location=device)
    sd = state.get("model_state_dict", state)
    cleaned = {}
    for k, v in sd.items():
        new_k = k
        if new_k.startswith("module."):
            new_k = new_k[len("module."):]
        if new_k.startswith("t."):
            new_k = "flow_net." + new_k[len("t.") :]
        cleaned[new_k] = v
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    return model


def build_transform(resize=None):
    ops = []
    if resize:
        ops.append(T.Resize(resize))
    ops += [T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)]
    return T.Compose(ops)


def denorm(x):
    return torch.clamp((x * 0.5) + 0.5, 0.0, 1.0)


def psnr(x, y, eps=1e-8):
    mse = torch.mean((x - y) ** 2)
    return 10 * torch.log10(1.0 / (mse + eps))


def load_list(root, split="test"):
    list_path = os.path.join(root, f"{split}list.txt")
    if not os.path.isfile(list_path):
        raise FileNotFoundError(f"Missing list file: {list_path}")
    with open(list_path, "r") as f:
        rels = [ln.strip() for ln in f if ln.strip()]
    # Auto-detect sequences prefix
    seq_root = os.path.join(root, "sequences")
    seq_root = seq_root if os.path.isdir(seq_root) else root
    return rels, seq_root


def main():
    ap = argparse.ArgumentParser(description="Evaluate OT-CFM interpolation on Vimeo90K")
    ap.add_argument("--config", required=True, help="Path to config YAML")
    ap.add_argument("--checkpoint", required=True, help="Path to checkpoint")
    ap.add_argument("--root", required=True, help="Vimeo90K root (contains sequences/ and lists)")
    ap.add_argument("--output", default="metrics_otcfm.json", help="Output JSON for metrics")
    ap.add_argument("--resize", nargs=2, type=int, metavar=("H", "W"),
                    help="Optional resize before inference")
    ap.add_argument("--max_samples", type=int, default=None, help="Limit number of test samples")
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    ap.add_argument("--amp", action="store_true", help="Enable autocast for inference")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.config, args.checkpoint, device)
    tfm = build_transform(tuple(args.resize) if args.resize else None)

    rels, seq_root = load_list(args.root, split="test")
    if args.max_samples:
        rels = rels[:args.max_samples]

    total_psnr = 0.0
    total_ssim = 0.0
    total_lpips = 0.0
    n = 0
    has_ssim = HAS_SSIM
    has_lpips = HAS_LPIPS
    lpips_fn: Optional[torch.nn.Module] = None
    if has_lpips:
        lpips_fn = lpips.LPIPS(net="alex").to(device)

    # latency stats
    times = []

    for rel in rels:
        triplet_dir = os.path.join(seq_root, rel)
        f1p = os.path.join(triplet_dir, "im1.png")
        f2p = os.path.join(triplet_dir, "im2.png")
        f3p = os.path.join(triplet_dir, "im3.png")
        if not (os.path.isfile(f1p) and os.path.isfile(f2p) and os.path.isfile(f3p)):
            continue

        f0 = tfm(Image.open(f1p).convert("RGB")).unsqueeze(0).to(device)
        f2 = tfm(Image.open(f3p).convert("RGB")).unsqueeze(0).to(device)
        gt = tfm(Image.open(f2p).convert("RGB")).unsqueeze(0).to(device)

        torch.cuda.synchronize(device) if device.type == "cuda" else None
        t0 = time.perf_counter()
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=args.amp):
            flow = model(f0, f2)
            pred = model.interpolate_frame(f0, f2)
        torch.cuda.synchronize(device) if device.type == "cuda" else None
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)  # ms

        pred_dn = denorm(pred)
        gt_dn = denorm(gt)

        total_psnr += psnr(pred_dn, gt_dn).item()
        if has_ssim:
            total_ssim += ssim_fn(pred_dn, gt_dn, data_range=1.0).item()
        if has_lpips and lpips_fn is not None:
            total_lpips += lpips_fn(pred_dn*2-1, gt_dn*2-1).item()

        n += 1

    if n == 0:
        raise RuntimeError("No valid samples evaluated.")

    metrics = {
        "num_samples": n,
        "psnr_mean": total_psnr / n,
        "ssim_mean": (total_ssim / n) if has_ssim else None,
        "lpips_mean": (total_lpips / n) if has_lpips else None,
        "latency_ms_mean": sum(times) / len(times),
        "latency_ms_std": (sum((t - sum(times)/len(times))**2 for t in times) / len(times))**0.5,
        "fps": 1000.0 / (sum(times)/len(times)),
        "has_ssim": has_ssim,
        "has_lpips": has_lpips,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

