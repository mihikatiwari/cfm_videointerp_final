#!/usr/bin/env python3
"""
Inference for Vimeo90K triplet interpolation using a trained OT-CFM model.

Given two endpoint frames (im1, im3), predicts the middle frame and optionally
outputs a flow visualization.
"""
import argparse
import os
import yaml
import torch
from PIL import Image
import torchvision.transforms as T
import colorsys
from typing import Dict

from src.models.flow_matching import OpticalFlowCFM


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    def to_obj(d):
        if isinstance(d, dict):
            return type("Cfg", (), {k: to_obj(v) for k, v in d.items()})
        return d
    return to_obj(cfg)


def denorm(t):
    # t in [-1,1] because of Normalize([0.5],[0.5]); map back to [0,1]
    return torch.clamp((t * 0.5) + 0.5, 0.0, 1.0)


def colorize_flow(flow):
    """Convert flow tensor (2,H,W) to RGB visualization using HSV wheel."""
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
            rgb[:, i, j] = torch.tensor(
                colorsys.hsv_to_rgb(
                    float(hsv[0, i, j]),
                    float(hsv[1, i, j]),
                    float(hsv[2, i, j]),
                )
            )
    return rgb


def main():
    parser = argparse.ArgumentParser(description="Vimeo90K interpolation inference")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--frame0", required=True, help="Path to first frame (im1)")
    parser.add_argument("--frame2", required=True, help="Path to third frame (im3)")
    parser.add_argument("--out", default="pred_mid.png", help="Output middle-frame PNG")
    parser.add_argument("--flow_viz", default=None, help="Optional output flow viz PNG")
    parser.add_argument("--resize", nargs=2, type=int, metavar=("H", "W"),
                        help="Optional resize (H W) before inference")
    parser.add_argument("--device", default="cuda", help="Device to run on (cuda or cpu)")
    args = parser.parse_args()

    if not os.path.isfile(args.frame0):
        raise FileNotFoundError(f"frame0 not found: {args.frame0}")
    if not os.path.isfile(args.frame2):
        raise FileNotFoundError(f"frame2 not found: {args.frame2}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    config = load_config(args.config)
    model = OpticalFlowCFM(config).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    sd = state.get("model_state_dict", state)
    cleaned = {}
    for k, v in sd.items():
        new_k = k
        if new_k.startswith("module."):
            new_k = new_k[len("module.") :]
        if new_k.startswith("t."):
            new_k = "flow_net." + new_k[len("t.") :]
        cleaned[new_k] = v
    model.load_state_dict(cleaned, strict=True)
    model.eval()

    tfm_list = [T.ToTensor(), T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])]
    if args.resize:
        H, W = args.resize
        tfm_list.insert(0, T.Resize((H, W)))
    tfm = T.Compose(tfm_list)

    f0 = tfm(Image.open(args.frame0).convert("RGB")).unsqueeze(0).to(device)
    f2 = tfm(Image.open(args.frame2).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        flow = model(f0, f2)  # (1,2,H,W)
        mid = model.interpolate_frame(f0, f2)  # (1,3,H,W)

    # Save midpoint
    mid_img = denorm(mid.squeeze(0).cpu())
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    T.ToPILImage()(mid_img).save(args.out)

    # Optional flow viz
    if args.flow_viz:
        flow_rgb = colorize_flow(flow[0].cpu())
        os.makedirs(os.path.dirname(args.flow_viz) or ".", exist_ok=True)
        T.ToPILImage()(flow_rgb).save(args.flow_viz)

    print("Saved:", args.out, ("and " + args.flow_viz if args.flow_viz else ""))


if __name__ == "__main__":
    main()

