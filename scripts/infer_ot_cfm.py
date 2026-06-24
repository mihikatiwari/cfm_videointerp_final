#!/usr/bin/env python3
"""
Inference and visualization for OT-CFM optical flow and frame interpolation.

Usage:
  python scripts/infer_ot_cfm.py \
    --config configs/default.yaml \
    --checkpoint checkpoints/otcfm_video_interpolation_ot_cfm_20251206_140216_best_epoch_1.pth \
    --frame0 path/to/frame0.png \
    --frame1 path/to/frame1.png \
    --out_dir ./viz_out
"""

import argparse
import os
import yaml
import torch
from PIL import Image
import torchvision.transforms as T
import colorsys
from src.models.flow_matching import OpticalFlowCFM


def load_config(config_path):
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    def to_obj(d):
        if isinstance(d, dict):
            return type("Cfg", (), {k: to_obj(v) for k, v in d.items()})
        return d
    return to_obj(cfg)


def clean_state_dict(state_dict):
    """Strip possible DistributedDataParallel 'module.' prefixes."""
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            cleaned[k[len("module."):]] = v
        else:
            cleaned[k] = v
    return cleaned


def colorize_flow(flow):
    """Convert flow tensor (2,H,W) to RGB visualization."""
    u, v = flow[0], flow[1]
    ang = torch.atan2(v, u)
    mag = torch.sqrt(u ** 2 + v ** 2)
    hsv = torch.zeros(3, *u.shape)
    hsv[0] = (ang + torch.pi) / (2 * torch.pi)  # hue
    hsv[1] = 1
    hsv[2] = (mag / (mag.max() + 1e-6)).clamp(0, 1)
    rgb = torch.zeros_like(hsv)
    for i in range(u.shape[0]):
        for j in range(u.shape[1]):
            rgb[:, i, j] = torch.tensor(colorsys.hsv_to_rgb(
                float(hsv[0, i, j]),
                float(hsv[1, i, j]),
                float(hsv[2, i, j])
            ))
    return rgb


def main():
    parser = argparse.ArgumentParser(description="OT-CFM inference and visualization")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--frame0", required=True, help="Path to first frame image")
    parser.add_argument("--frame1", required=True, help="Path to second frame image")
    parser.add_argument("--out_dir", default="./viz_out", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not os.path.isfile(args.frame0):
        raise FileNotFoundError(f"frame0 not found: {args.frame0}")
    if not os.path.isfile(args.frame1):
        raise FileNotFoundError(f"frame1 not found: {args.frame1}")

    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = OpticalFlowCFM(config).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    sd = state.get("model_state_dict", state)
    sd = clean_state_dict(sd)
    model.load_state_dict(sd, strict=True)
    model.eval()

    tfm = T.Compose([
        T.Resize((384, 512)),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    f0 = tfm(Image.open(args.frame0).convert("RGB")).unsqueeze(0).to(device)
    f1 = tfm(Image.open(args.frame1).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        flow = model(f0, f1)                   # (1,2,H,W)
        mid = model.interpolate_frame(f0, f1)  # (1,3,H,W)

    # Save midpoint
    mid_img = (mid.clamp(-1, 1) * 0.5 + 0.5).squeeze(0).cpu()
    T.ToPILImage()(mid_img).save(os.path.join(args.out_dir, "mid_frame.png"))

    # Save flow visualization
    flow_rgb = colorize_flow(flow[0].cpu())
    T.ToPILImage()(flow_rgb).save(os.path.join(args.out_dir, "flow_viz.png"))

    print("Saved outputs to", args.out_dir)


if __name__ == "__main__":
    main()

