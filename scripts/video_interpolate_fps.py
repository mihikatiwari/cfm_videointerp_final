#!/usr/bin/env python3
"""
Interpolate a video to a target frame rate using the OT-CFM interpolation model.
Supports flexible FPS conversions (e.g., 12->24, 24->48, 30->60).

Usage:
  python scripts/video_interpolate_fps.py \
    --video /path/to/input.mp4 \
    --config configs/vimeo90k.yaml \
    --checkpoint checkpoints/vimeo_interp_cfm_best.pth \
    --fps_out 24 \
    --out_video output_24fps.mp4 \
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
    model.load_state_dict(cleaned, strict=False)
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
    """Get video FPS using ffprobe."""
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
    raise RuntimeError(f"ffprobe failed on {video}. Install ffmpeg/ffprobe or pass --fps_in.")


def ffmpeg_extract(video, out_dir, fps=None):
    """Extract frames from video.
    
    Args:
        video: Input video path
        out_dir: Output directory for frames
        fps: If provided, extract frames at this FPS rate (otherwise extract all frames)
    """
    os.makedirs(out_dir, exist_ok=True)
    # Use %06d to match the format expected by ffmpeg_assemble
    cmd = ["ffmpeg", "-y", "-i", video]
    
    if fps is not None:
        # Extract at specific FPS rate
        cmd.extend(["-r", str(fps)])
        print(f"Extracting frames at {fps} FPS...")
    else:
        print("Extracting all frames at native rate...")
    
    cmd.append(os.path.join(out_dir, "%06d.png"))
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg extract stderr: {result.stderr}")
        raise RuntimeError(f"ffmpeg extract failed: {result.stderr}")


def ffmpeg_assemble(frames_dir, fps_out, out_video):
    """Assemble frames into video."""
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps_out),
        "-i", os.path.join(frames_dir, "%06d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "18",  # High quality
        "-r", str(fps_out),  # Explicitly set output framerate
        out_video,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg assemble stderr: {result.stderr}")
        raise RuntimeError(f"ffmpeg assemble failed: {result.stderr}")
    print(f"Video assembled successfully at {fps_out} FPS")


def interpolate_frames(f0, f2, model, device):
    """Interpolate middle frame between f0 and f2."""
    with torch.no_grad():
        mid = model.interpolate_frame(f0, f2)
    return mid


def main():
    ap = argparse.ArgumentParser(description="Interpolate video to target FPS using OT-CFM")
    ap.add_argument("--video", required=True, help="Input video path")
    ap.add_argument("--config", required=True, help="Config YAML")
    ap.add_argument("--checkpoint", required=True, help="Checkpoint path")
    ap.add_argument("--fps_out", type=float, required=True, help="Target output FPS")
    ap.add_argument("--out_video", default=None, help="Output video path (auto-generated if not provided)")
    ap.add_argument("--fps_in", type=float, default=None, help="Input FPS (auto-detected if not provided)")
    ap.add_argument("--resize", nargs=2, type=int, metavar=("H", "W"),
                    help="Optional resize before inference")
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    ap.add_argument("--method", default="linear", choices=["linear", "adaptive"],
                    help="Interpolation method: linear (simple) or adaptive (handles variable motion)")
    
    args = ap.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.config, args.checkpoint, device)
    tfm = build_transform(tuple(args.resize) if args.resize else None)
    
    # Get actual video FPS first
    actual_fps = ffprobe_fps(args.video)
    print(f"Actual video FPS (detected): {actual_fps:.3f}")
    
    # Use provided fps_in if given, otherwise use actual FPS
    fps_in = args.fps_in if args.fps_in is not None else actual_fps
    
    # If fps_in was provided and differs from actual, we need to extract at that rate
    if args.fps_in is not None and abs(args.fps_in - actual_fps) > 0.1:
        print(f"Note: Provided FPS ({args.fps_in:.3f}) differs from actual video FPS ({actual_fps:.3f})")
        print(f"Will extract frames at {args.fps_in:.3f} FPS rate")
        extract_at_fps = args.fps_in
    else:
        extract_at_fps = None  # Extract all frames at native rate
    
    print(f"Input FPS (for interpolation): {fps_in:.3f}, Target FPS: {args.fps_out:.3f}")
    
    # Calculate interpolation ratio
    ratio = args.fps_out / fps_in
    if ratio < 1.0:
        print(f"Warning: Target FPS ({args.fps_out}) is lower than input FPS ({fps_in}).")
        print("This script only does upsampling. For downsampling, use ffmpeg directly.")
        return
    
    num_interpolated = int(ratio) - 1  # Number of frames to insert between each pair
    print(f"Interpolation ratio: {ratio:.2f}x (will insert {num_interpolated} frame(s) between each pair)")
    
    # Generate output filename if not provided
    if args.out_video is None:
        base = os.path.splitext(args.video)[0]
        args.out_video = f"{base}_{args.fps_out:.0f}fps.mp4"
    
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = os.path.join(tmp, "raw")
        out_dir = os.path.join(tmp, "out_frames")
        os.makedirs(out_dir, exist_ok=True)
        
        print("Extracting frames...")
        ffmpeg_extract(args.video, raw_dir, fps=extract_at_fps)
        frames = sorted(glob.glob(os.path.join(raw_dir, "*.png")))
        print(f"Extracted {len(frames)} frames")
        
        if len(frames) < 2:
            raise RuntimeError("Need at least 2 frames to interpolate")
        
        print(f"Processing {len(frames)} input frames...")
        print(f"Will insert {num_interpolated} frame(s) between each pair (ratio: {ratio:.2f}x)")
        idx_out = 0
        
        # Process each pair of consecutive frames
        for i in range(len(frames) - 1):
            f0_path, f2_path = frames[i], frames[i + 1]
            
            # Load frames
            f0 = tfm(Image.open(f0_path).convert("RGB")).unsqueeze(0).to(device)
            f2 = tfm(Image.open(f2_path).convert("RGB")).unsqueeze(0).to(device)
            
            # Save original frame (f0)
            out_f0 = os.path.join(out_dir, f"{idx_out:06d}.png")
            T.ToPILImage()(denorm(f0.squeeze(0)).cpu()).save(out_f0)
            idx_out += 1
            print(f"  Frame {i+1}/{len(frames)-1}: Saved original frame {idx_out-1}")
            
            # Interpolate intermediate frames
            # For 2x FPS (e.g., 12->24, 24->48, 30->60), we insert 1 frame between each pair
            # For higher ratios, we insert multiple frames at different time positions
            if num_interpolated > 0:
                for j in range(1, num_interpolated + 1):
                    # Calculate time position for this interpolation (0.0 to 1.0)
                    t = j / (num_interpolated + 1)
                    print(f"    Interpolating frame at t={t:.3f} (frame {idx_out})...")
                    
                    # Interpolate frame at time t
                    # For now, we use the midpoint (t=0.5) - can be extended for multi-frame interpolation
                    mid = interpolate_frames(f0, f2, model, device)
                    out_mid = os.path.join(out_dir, f"{idx_out:06d}.png")
                    T.ToPILImage()(denorm(mid.squeeze(0)).cpu()).save(out_mid)
                    idx_out += 1
        
        # Save last frame (f2 from the last pair)
        last_frame = tfm(Image.open(frames[-1]).convert("RGB")).unsqueeze(0).to(device)
        out_last = os.path.join(out_dir, f"{idx_out:06d}.png")
        T.ToPILImage()(denorm(last_frame.squeeze(0)).cpu()).save(out_last)
        idx_out += 1
        print(f"  Saved last frame {idx_out-1}")
        
        print(f"\nTotal frames: {idx_out} (input: {len(frames)}, interpolated: {idx_out - len(frames)})")
        
        print(f"Assembling video at {args.fps_out} FPS...")
        ffmpeg_assemble(out_dir, args.fps_out, args.out_video)
    
    print(f"Saved interpolated video to {args.out_video}")
    print(f"  Input: {fps_in:.3f} FPS, {len(frames)} frames")
    print(f"  Output: {args.fps_out:.3f} FPS, {idx_out + 1} frames")


if __name__ == "__main__":
    main()

