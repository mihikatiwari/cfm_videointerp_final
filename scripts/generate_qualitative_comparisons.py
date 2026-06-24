#!/usr/bin/env python3
"""
Generate qualitative comparison images for report/poster.
Creates side-by-side comparisons of: Ground Truth, TOFlow, OT-CFM (our model), and Flow Fields.

Usage:
  python scripts/generate_qualitative_comparisons.py \
    --config configs/vimeo90k.yaml \
    --checkpoint_cfm checkpoints/vimeo_interp_cfm_best.pth \
    --checkpoint_toflow checkpoints/toflow_model.pth \
    --data_root /path/to/vimeo90k \
    --sequences 00004/0432 00031/0576 00072/0097 \
    --output_dir results/qualitative_comparisons
"""
import argparse
import os
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from torchvision.utils import save_image, make_grid
import numpy as np
import yaml
import colorsys

from src.models.flow_matching import OpticalFlowCFM


def to_obj(d):
    if isinstance(d, dict):
        return type("Cfg", (), {k: to_obj(v) for k, v in d.items()})
    return d


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def denorm(x):
    """Denormalize from [-1, 1] to [0, 1]"""
    return torch.clamp((x * 0.5) + 0.5, 0.0, 1.0)


def load_model(config_path, checkpoint, device):
    """Load CFM model from checkpoint."""
    cfg_dict = load_config(config_path)
    cfg = to_obj(cfg_dict)
    model = OpticalFlowCFM(cfg).to(device)
    
    state = torch.load(checkpoint, map_location=device)
    sd = state.get("model_state_dict", state)
    cleaned = {}
    for k, v in sd.items():
        new_k = k
        if new_k.startswith("module."):
            new_k = new_k[len("module."):]
        if new_k.startswith("t."):
            new_k = "flow_net." + new_k[len("t."):]
        cleaned[new_k] = v
    model.load_state_dict(cleaned, strict=False)
    model.eval()
    return model


def load_toflow_model(checkpoint, device):
    """Load TOFlow model - placeholder for actual TOFlow implementation."""
    # TODO: Replace with actual TOFlow model loading
    # For now, return None and skip TOFlow if not available
    print(f"Warning: TOFlow model loading not implemented. Skipping TOFlow comparisons.")
    return None


def visualize_flow(flow, max_mag=None):
    """
    Visualize optical flow as RGB image.
    Hue = direction, Value = magnitude.
    """
    import colorsys
    
    # flow: (1, 2, H, W)
    flow_np = flow.squeeze(0).cpu().numpy()
    u, v = flow_np[0], flow_np[1]
    
    # Compute magnitude and angle
    magnitude = np.sqrt(u**2 + v**2)
    angle = np.arctan2(v, u)
    
    if max_mag is None:
        max_mag = np.percentile(magnitude, 95)  # Use 95th percentile to avoid outliers
    
    # Normalize magnitude to [0, 1]
    magnitude_norm = np.clip(magnitude / (max_mag + 1e-8), 0, 1)
    
    # Convert to HSV then RGB
    H, W = u.shape
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    
    for i in range(H):
        for j in range(W):
            h = (angle[i, j] + np.pi) / (2 * np.pi)  # Normalize angle to [0, 1]
            s = 1.0
            v_val = magnitude_norm[i, j]
            rgb[i, j] = colorsys.hsv_to_rgb(h, s, v_val)
    
    # Convert to tensor (C, H, W)
    rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    return rgb_tensor


def process_sequence(seq_path, cfm_model, toflow_model, device, output_dir, seq_name):
    """Process a single sequence and generate comparison images."""
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3)
    ])
    
    # Load frames
    f0_path = os.path.join(seq_path, "im1.png")
    f1_path = os.path.join(seq_path, "im2.png")  # Ground truth
    f2_path = os.path.join(seq_path, "im3.png")
    
    if not all(os.path.exists(p) for p in [f0_path, f1_path, f2_path]):
        print(f"Warning: Missing frames for {seq_name}, skipping...")
        return
    
    f0_img = Image.open(f0_path).convert("RGB")
    f1_img = Image.open(f1_path).convert("RGB")
    f2_img = Image.open(f2_path).convert("RGB")
    
    f0 = transform(f0_img).unsqueeze(0).to(device)
    f1 = transform(f1_img).unsqueeze(0).to(device)
    f2 = transform(f2_img).unsqueeze(0).to(device)
    
    # Generate predictions
    with torch.no_grad():
        # CFM prediction
        cfm_flow = cfm_model(f0, f2)
        cfm_pred = cfm_model.interpolate_frame(f0, f2)
        
        # TOFlow prediction (if available)
        toflow_pred = None
        if toflow_model is not None:
            # TODO: Implement TOFlow inference
            pass
    
    # Denormalize
    f0_dn = denorm(f0)
    f1_dn = denorm(f1)  # GT
    f2_dn = denorm(f2)
    cfm_pred_dn = denorm(cfm_pred)
    
    # Visualize flow
    cfm_flow_viz = visualize_flow(cfm_flow)
    
    # Create comparison grid
    # Row 1: GT, TOFlow (or placeholder), CFM
    # Row 2: Flow field visualization
    images_to_grid = []
    
    # Ground Truth
    images_to_grid.append(f1_dn)
    
    # TOFlow (or placeholder if not available)
    if toflow_pred is not None:
        images_to_grid.append(denorm(toflow_pred))
    else:
        # Placeholder: use GT with a label overlay
        placeholder = f1_dn.clone()
        images_to_grid.append(placeholder)
    
    # CFM prediction
    images_to_grid.append(cfm_pred_dn)
    
    # Flow field
    images_to_grid.append(cfm_flow_viz)
    
    # Create grid: 2x2 layout
    grid = make_grid(images_to_grid, nrow=2, padding=10, pad_value=1.0)
    
    # Save comparison
    output_path = os.path.join(output_dir, f"{seq_name.replace('/', '_')}_comparison.png")
    save_image(grid, output_path)
    print(f"Saved comparison to {output_path}")
    
    # Also save individual images for higher quality
    individual_dir = os.path.join(output_dir, seq_name.replace('/', '_'))
    os.makedirs(individual_dir, exist_ok=True)
    
    save_image(f1_dn, os.path.join(individual_dir, "ground_truth.png"))
    if toflow_pred is not None:
        save_image(denorm(toflow_pred), os.path.join(individual_dir, "toflow.png"))
    save_image(cfm_pred_dn, os.path.join(individual_dir, "cfm.png"))
    save_image(cfm_flow_viz, os.path.join(individual_dir, "flow_field.png"))
    
    # Save pixel difference maps
    diff_cfm = torch.abs(cfm_pred_dn - f1_dn)
    diff_cfm_vis = diff_cfm.repeat(1, 3, 1, 1) if diff_cfm.shape[1] == 1 else diff_cfm
    diff_cfm_vis = torch.clamp(diff_cfm_vis * 5, 0, 1)  # Amplify for visibility
    save_image(diff_cfm_vis, os.path.join(individual_dir, "pixel_diff_cfm.png"))
    
    if toflow_pred is not None:
        diff_toflow = torch.abs(denorm(toflow_pred) - f1_dn)
        diff_toflow_vis = diff_toflow.repeat(1, 3, 1, 1) if diff_toflow.shape[1] == 1 else diff_toflow
        diff_toflow_vis = torch.clamp(diff_toflow_vis * 5, 0, 1)
        save_image(diff_toflow_vis, os.path.join(individual_dir, "pixel_diff_toflow.png"))


def main():
    parser = argparse.ArgumentParser(description="Generate qualitative comparison images")
    parser.add_argument("--config", required=True, help="Config YAML file")
    parser.add_argument("--checkpoint_cfm", required=True, help="CFM model checkpoint")
    parser.add_argument("--checkpoint_toflow", default=None, help="TOFlow model checkpoint (optional)")
    parser.add_argument("--data_root", required=True, help="Vimeo90K dataset root")
    parser.add_argument("--sequences", nargs="+", required=True, 
                       help="Sequence paths relative to sequences/ (e.g., 00004/0432)")
    parser.add_argument("--output_dir", default="results/qualitative_comparisons", 
                       help="Output directory for comparison images")
    parser.add_argument("--device", default="cuda", help="Device to use")
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load models
    print("Loading CFM model...")
    cfm_model = load_model(args.config, args.checkpoint_cfm, device)
    
    toflow_model = None
    if args.checkpoint_toflow and os.path.exists(args.checkpoint_toflow):
        print("Loading TOFlow model...")
        toflow_model = load_toflow_model(args.checkpoint_toflow, device)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process each sequence
    # Auto-detect sequences directory (may or may not have "sequences" subfolder)
    seq_root = os.path.join(args.data_root, "sequences")
    if not os.path.isdir(seq_root):
        # Try without "sequences" subfolder
        seq_root = args.data_root
        if not os.path.isdir(seq_root):
            raise FileNotFoundError(f"Data root directory not found: {args.data_root}")
        print(f"Using data root directly (no 'sequences' subfolder): {seq_root}")
    else:
        print(f"Using sequences directory: {seq_root}")
    
    processed = 0
    for seq_rel in args.sequences:
        seq_path = os.path.join(seq_root, seq_rel)
        if not os.path.isdir(seq_path):
            print(f"Warning: Sequence path not found: {seq_path}, skipping...")
            continue
        
        try:
            seq_name = seq_rel.replace('/', '_')
            print(f"Processing sequence: {seq_name}...")
            process_sequence(seq_path, cfm_model, toflow_model, device, args.output_dir, seq_name)
            processed += 1
        except Exception as e:
            print(f"ERROR: Failed to process {seq_rel}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\nProcessed {processed}/{len(args.sequences)} sequences")
    print(f"All comparisons saved to {args.output_dir}")


if __name__ == "__main__":
    main()

