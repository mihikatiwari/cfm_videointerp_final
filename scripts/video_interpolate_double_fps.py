#!/usr/bin/env python3
"""
Interpolate a video to 2× its source frame rate using the OT-CFM interpolation model.
Automatically reads input FPS via ffprobe (can override with --fps_out).

Usage:
  export PYTHONPATH="$(pwd):$PYTHONPATH"
  python scripts/video_interpolate_double_fps.py \
    --video /path/to/input.mp4 \
    --config configs/vimeo90k.yaml \
    --checkpoint checkpoints/vimeo_interp_best.pth \
    --out_video output_2x.mp4 \
    --device cuda
"""
import argparse
import os
import subprocess
import glob
import tempfile

import torch
from PIL import Image
import torchvision.transforms as T
import yaml

from src.models.flow_matching import OpticalFlowCFM


def to_obj(d):
    if isinstance(d, dict):
        return type("Cfg", (), {k: to_obj(v) for k, v in d.items()})
    return d


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_model(config_path, checkpoint, device):
    cfg = to_obj(load_config(config_path))
    model = OpticalFlowCFM(cfg).to(device)
    state = torch.load(checkpoint, map_location=device)
    sd = state.get("model_state_dict", state)
    cleaned = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        if k.startswith("t."):
            k = "flow_net." + k[len("t."):]
        cleaned[k] = v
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


def _parse_fps(out_str):
    if "/" in out_str:
        num, den = out_str.split("/")
        return float(num) / float(den)
    return float(out_str)


def ffprobe_fps(video):
    # Try avg_frame_rate first (better for VFR); fallback to r_frame_rate
    for entry in ("avg_frame_rate", "r_frame_rate"):
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", f"stream={entry}",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video,
        ]
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode().strip()
            return _parse_fps(out)
        except subprocess.CalledProcessError:
            continue
    raise RuntimeError(
        f"ffprobe failed on {video}. Install ffmpeg/ffprobe or pass --fps_in/--fps_out."
    )


def ffmpeg_extract(video, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-i", video, os.path.join(out_dir, "%05d.png")]
    subprocess.check_call(cmd)


def ffmpeg_assemble(frames_dir, fps_out, out_video):
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps_out),
        "-i", os.path.join(frames_dir, "%06d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        out_video,
    ]
    subprocess.check_call(cmd)


def main():
    ap = argparse.ArgumentParser(description="Double a video's FPS via interpolation")
    ap.add_argument("--video", required=True, help="Input video path")
    ap.add_argument("--config", required=True, help="Config YAML")
    ap.add_argument("--checkpoint", required=True, help="Checkpoint path")
    ap.add_argument("--out_video", default="out_2x.mp4", help="Output video path")
    ap.add_argument("--resize", nargs=2, type=int, metavar=("H", "W"),
                    help="Optional resize before inference")
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    ap.add_argument("--fps_in", type=float, default=None,
                    help="Override detected input FPS (useful if ffprobe misreports).")
    ap.add_argument("--fps_out", type=float, default=None,
                    help="Output FPS; if not set, uses 2× input FPS (via ffprobe)")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.config, args.checkpoint, device)
    tfm = build_transform(tuple(args.resize) if args.resize else None)

    fps_in = args.fps_in
    if fps_in is None:
        fps_in = ffprobe_fps(args.video)
    fps_out = args.fps_out if args.fps_out is not None else fps_in * 2.0

    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = os.path.join(tmp, "raw")
        out_dir = os.path.join(tmp, "out_frames")
        os.makedirs(out_dir, exist_ok=True)

        ffmpeg_extract(args.video, raw_dir)
        frames = sorted(glob.glob(os.path.join(raw_dir, "*.png")))
        if len(frames) < 2:
            raise RuntimeError("Need at least 2 frames to interpolate")

        idx_out = 0
        last_frame_tensor = None

        for i in range(len(frames) - 1):
            f0_path, f2_path = frames[i], frames[i + 1]
            f0 = tfm(Image.open(f0_path).convert("RGB")).unsqueeze(0).to(device)
            f2 = tfm(Image.open(f2_path).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                flow = model(f0, f2)
                mid = model.interpolate_frame(f0, f2)

            out_f0 = os.path.join(out_dir, f"{idx_out:06d}.png")
            T.ToPILImage()(denorm(f0.squeeze(0)).cpu()).save(out_f0)
            idx_out += 1

            out_mid = os.path.join(out_dir, f"{idx_out:06d}.png")
            T.ToPILImage()(denorm(mid.squeeze(0)).cpu()).save(out_mid)
            idx_out += 1
            last_frame_tensor = f2

        out_last = os.path.join(out_dir, f"{idx_out:06d}.png")
        if last_frame_tensor is None:
            last_frame_tensor = tfm(Image.open(frames[-1]).convert("RGB")).unsqueeze(0).to(device)
        T.ToPILImage()(denorm(last_frame_tensor.squeeze(0)).cpu()).save(out_last)

        ffmpeg_assemble(out_dir, fps_out=fps_out, out_video=args.out_video)

    print(f"Saved interpolated video to {args.out_video} (fps_in={fps_in:.3f}, fps_out={fps_out:.3f})")


if __name__ == "__main__":
    main()

