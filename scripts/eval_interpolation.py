#!/usr/bin/env python3
"""
Evaluate interpolation on Vimeo90K triplets with PSNR/SSIM/LPIPS and latency.
Works with the OT-CFM model; baseline hooks can be added by implementing a
`BaselineModel` wrapper with the same interface as OpticalFlowCFM below.
"""
import argparse
import csv
import os
import time
import math
from typing import Dict, Optional, Tuple, List

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torchvision.transforms as T

try:
    from torchmetrics.functional import ssim as tm_ssim
except Exception:
    tm_ssim = None

try:
    import lpips  # type: ignore
except Exception:
    lpips = None

import yaml

from src.models.flow_matching import OpticalFlowCFM


def to_obj(d):
    if isinstance(d, dict):
        return type("Cfg", (), {k: to_obj(v) for k, v in d.items()})
    return d


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


class VimeoTripletDataset(Dataset):
    def __init__(self, root: str, list_file: str, resize: Optional[Tuple[int, int]] = None, max_samples: Optional[int] = None):
        self.root = root
        self.resize = resize
        list_path = os.path.join(root, list_file)
        if not os.path.isfile(list_path):
            raise FileNotFoundError(f"Missing list file: {list_path}")
        with open(list_path, "r") as f:
            samples = [ln.strip() for ln in f if ln.strip()]
        if max_samples:
            samples = samples[:max_samples]
        self.samples = samples
        ops = []
        if resize:
            ops.append(T.Resize(resize))
        ops += [T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)]
        self.tfm = T.Compose(ops)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rel = self.samples[idx]
        base = os.path.join(self.root, "sequences", rel)
        f0 = Image.open(os.path.join(base, "im1.png")).convert("RGB")
        f1 = Image.open(os.path.join(base, "im2.png")).convert("RGB")
        f2 = Image.open(os.path.join(base, "im3.png")).convert("RGB")
        return self.tfm(f0), self.tfm(f1), self.tfm(f2)


def psnr(pred, target):
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return torch.tensor(float("inf"), device=pred.device)
    return 10 * torch.log10(1.0 / mse)


def ssim(pred, target):
    if tm_ssim is None:
        return None
    # torchmetrics expects (N,C,H,W) in [0,1]; we supply denormed batch=1
    return tm_ssim(pred, target, data_range=1.0)


def lpips_metric():
    if lpips is None:
        return None
    return lpips.LPIPS(net='vgg').eval()


def denorm(x):
    return torch.clamp((x * 0.5) + 0.5, 0.0, 1.0)


def load_model(config_path, checkpoint, device, amp: bool):
    cfg_dict = load_config(config_path)
    cfg = to_obj(cfg_dict)
    model = OpticalFlowCFM(cfg).to(device)
    state = torch.load(checkpoint, map_location=device)
    sd = state.get("model_state_dict", state)
    cleaned = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module.") :]
        if nk.startswith("t."):
            nk = "flow_net." + nk[len("t.") :]
        cleaned[nk] = v
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def evaluate(args):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dataset = VimeoTripletDataset(
        root=args.data_root,
        list_file=args.list_file,
        resize=tuple(args.resize) if args.resize else None,
        max_samples=args.max_samples
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = load_model(args.config, args.checkpoint, device, args.amp)
    lpips_fn = lpips_metric()
    if lpips_fn is not None:
        lpips_fn = lpips_fn.to(device)

    rows: List[Dict] = []
    total_time = 0.0
    total_mem = 0
    n = 0

    for idx, (f0, f1, f2) in enumerate(loader):
        f0 = f0.to(device, non_blocking=True)
        f1 = f1.to(device, non_blocking=True)
        f2 = f2.to(device, non_blocking=True)

        torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
        start = time.perf_counter()
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=args.amp):
                mid = model.interpolate_frame(f0, f2)
        torch.cuda.synchronize(device) if device.type == "cuda" else None
        end = time.perf_counter()
        infer_ms = (end - start) * 1000
        mem = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0

        pred = denorm(mid)
        gt = denorm(f1)

        psnr_val = psnr(pred, gt).item()
        ssim_val = ssim(pred, gt)
        ssim_val = ssim_val.item() if ssim_val is not None else None
        lpips_val = None
        if lpips_fn is not None:
            lpips_val = lpips_fn(pred, gt).mean().item()

        rows.append({
            "index": idx,
            "psnr": psnr_val,
            "ssim": ssim_val,
            "lpips": lpips_val,
            "infer_ms": infer_ms,
            "peak_mem_bytes": mem,
        })
        total_time += infer_ms
        total_mem += mem
        n += 1

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "psnr", "ssim", "lpips", "infer_ms", "peak_mem_bytes"])
        writer.writeheader()
        writer.writerows(rows)

    psnr_mean = sum(r["psnr"] for r in rows) / n
    ssim_vals = [r["ssim"] for r in rows if r["ssim"] is not None]
    lpips_vals = [r["lpips"] for r in rows if r["lpips"] is not None]
    ssim_mean = sum(ssim_vals)/len(ssim_vals) if ssim_vals else None
    lpips_mean = sum(lpips_vals)/len(lpips_vals) if lpips_vals else None
    print(f"Samples: {n}")
    print(f"PSNR mean: {psnr_mean:.4f}")
    if ssim_mean is not None:
        print(f"SSIM mean: {ssim_mean:.4f}")
    else:
        print("SSIM not available (torchmetrics not installed).")
    if lpips_mean is not None:
        print(f"LPIPS mean: {lpips_mean:.4f}")
    else:
        print("LPIPS not available (lpips not installed).")
    print(f"Avg inference time (ms/frame): {total_time/n:.3f}")
    if device.type == "cuda":
        print(f"Avg peak memory (MB): {total_mem/(n*1024*1024):.2f}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--list_file", default="testlist.txt")
    ap.add_argument("--resize", nargs=2, type=int, metavar=("H", "W"))
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_csv", default="logs/eval_metrics.csv")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)

