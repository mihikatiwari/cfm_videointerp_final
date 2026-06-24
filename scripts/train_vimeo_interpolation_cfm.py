#!/usr/bin/env python3
"""
Training script for Vimeo90K interpolation using true CFM loss.
This implements proper Conditional Flow Matching training with:
- Time sampling t ~ U[0,1]
- CFM velocity loss: ||v_θ(x_t, t) - (u_gt - x_0)||²
- Photometric loss: ||W(I_0, 0.5*u_pred) - I_1||₁
"""
import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.utils import save_image
import csv

from src.data.vimeo90k_triplet import Vimeo90KTriplet
from src.models.flow_matching import OpticalFlowCFM
from src.utils.flow_estimator import create_flow_estimator


def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg

def to_obj(d):
    if isinstance(d, dict):
        return type("Cfg", (), {k: to_obj(v) for k, v in d.items()})
    return d


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend="nccl")
    return world_size, rank, local_rank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--log_csv", default="./logs/vimeo_cfm_train_log.csv",
                        help="Path to write epoch-wise train/val losses (CSV).")
    parser.add_argument("--viz_dir", default="./logs/viz",
                        help="Directory to save sample predictions per epoch.")
    parser.add_argument("--ckpt_dir", default="./checkpoints",
                        help="Directory to save checkpoints.")
    args = parser.parse_args()

    # Check if config file exists
    if not os.path.isfile(args.config):
        print(f"ERROR: Config file not found: {args.config}")
        print(f"Current directory: {os.getcwd()}")
        print(f"Config path (absolute): {os.path.abspath(args.config)}")
        raise FileNotFoundError(f"Config file not found: {args.config}")

    try:
        config = load_config(args.config)
    except Exception as e:
        print(f"ERROR: Failed to load config from {args.config}: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    cfg_obj = to_obj(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ddp = config["compute"].get("ddp", False)
    if ddp:
        world_size, rank, local_rank = setup_ddp()
        is_main = rank == 0
        # In DDP, each process should use its local device
        device = torch.device(f"cuda:{local_rank}")
    else:
        world_size, rank, local_rank = 1, 0, 0
        is_main = True

    # Create flow estimator for pseudo-GT flow (RAFT if available)
    use_raft = config.get("flow_matching", {}).get("use_raft", True)
    flow_estimator, estimator_type = create_flow_estimator(cfg_obj, device=device, use_raft=use_raft)
    
    if is_main:
        print(f"✅ Flow estimator created successfully")
        if estimator_type == "RAFT":
            print("   Using RAFT for high-quality pseudo-GT flow")
        else:
            print("   Using simple gradient-based estimator")
            if use_raft:
                print("   (RAFT was requested but not available - install RAFT for better results)")
    
    def flow_gt_fn(frame_0, frame_1):
        """Wrapper to compute pseudo-GT flow."""
        with torch.no_grad():
            # Flow estimator expects frames in [-1, 1] (which they already are)
            flow = flow_estimator(frame_0, frame_1)
        return flow

    # Data
    train_dataset = Vimeo90KTriplet(
        root=config["data"]["root_dir"],
        split="train",
        max_samples=config["data"].get("max_samples"),
    )
    val_dataset = Vimeo90KTriplet(
        root=config["data"]["root_dir"],
        split="test",
        max_samples=config["data"].get("max_samples_val"),
    )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if ddp else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if ddp else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["data"]["batch_size"] // world_size,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        num_workers=config["data"]["num_workers"],
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["data"]["batch_size"] // world_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=config["data"]["num_workers"],
        pin_memory=True,
        drop_last=False,
        persistent_workers=True,
        prefetch_factor=2,
    )

    # Model with flow estimator
    model = OpticalFlowCFM(cfg_obj, optical_flow_gt_fn=flow_gt_fn)
    model.to(device)
    if ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # Optim
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["lr"]),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=config["compute"]["mixed_precision"])
    l1 = nn.L1Loss()
    mse = nn.MSELoss()

    # Loss weights
    use_cfm = config["flow_matching"].get("use_cfm_loss", True)
    lambda_fm = config["flow_matching"].get("flow_matching_loss_weight", 1.0)
    lambda_photo = config["flow_matching"].get("photometric_loss_weight", 1.0)

    def denorm(t):
        return torch.clamp((t * 0.5) + 0.5, 0.0, 1.0)

    def run_epoch(loader, train=True, save_example_path=None):
        model.train(train)
        total_loss = 0.0
        total_fm_loss = 0.0
        total_photo_loss = 0.0
        saved_example = False
        n_samples = 0
        
        with torch.set_grad_enabled(train):
            for batch_idx, batch in enumerate(loader):
                f0, f1, f2 = [t.to(device) for t in batch]
                B = f0.size(0)
                
                with torch.cuda.amp.autocast(enabled=config["compute"]["mixed_precision"]):
                    base_model = model.module if ddp else model
                    
                    if use_cfm and train:
                        # TRUE CFM TRAINING: Using RAFT pseudo-GT flow
                        # Sample time t ~ U[0,1] for CFM training
                        t = torch.rand(B, device=device)
                        
                        # Get pseudo-GT flow from f0 to f2 using RAFT (or simple estimator)
                        u_gt_full = flow_gt_fn(f0, f2)  # High-quality flow from RAFT
                        u_gt = u_gt_full
                        
                        # Sample noise x0
                        H, W = f0.shape[-2:]
                        x0 = torch.randn(B, 2, H, W, device=device) * config["flow_matching"]["noise_std"]
                        
                        # Compute interpolated flow: x_t = (1-t)*x0 + t*u_gt
                        t_expanded = t[:, None, None, None]
                        x_t = (1 - t_expanded) * x0 + t_expanded * u_gt
                        
                        # Target velocity: u_gt - x0
                        target_velocity = u_gt - x0
                        
                        # Network input: [f0, f2, x_t]
                        model_input = torch.cat([f0, f2, x_t], dim=1)
                        pred_velocity = base_model.flow_net(model_input, t)
                        
                        # CFM loss: MSE between predicted and target velocity
                        loss_fm = mse(pred_velocity, target_velocity)
                        
                        # Photometric loss: Use predicted flow to interpolate and compare with GT
                        # Generate flow at t=0 for interpolation (single-step inference)
                        x0_eval = torch.randn(B, 2, H, W, device=device) * config["flow_matching"]["noise_std"]
                        model_input_eval = torch.cat([f0, f2, x0_eval], dim=1)
                        t_zero = torch.zeros(B, device=device)
                        v_eval = base_model.flow_net(model_input_eval, t_zero)
                        u_pred = x0_eval + v_eval
                        
                        # Use half flow for midpoint interpolation
                        pred_mid = base_model.warp_frame(f0, 0.5 * u_pred)
                        loss_photo = l1(pred_mid, f1)
                        
                        # Combined loss: CFM + photometric
                        loss = lambda_fm * loss_fm + lambda_photo * loss_photo
                        
                        total_fm_loss += loss_fm.item() * B
                        total_photo_loss += loss_photo.item() * B
                    else:
                        # Validation: Compute losses but don't backprop
                        base_model = model.module if ddp else model
                        # For validation, compute flow and interpolation
                        pred_mid = base_model.interpolate_frame(f0, f2)
                        loss_photo = l1(pred_mid, f1)
                        # For validation, we don't compute CFM loss (too expensive), just photometric
                        loss_fm = torch.tensor(0.0, device=device)
                        loss = loss_photo
                        
                        # Accumulate validation losses
                        total_fm_loss += loss_fm.item() * B
                        total_photo_loss += loss_photo.item() * B
                    
                    if train:
                        optimizer.zero_grad(set_to_none=True)
                        scaler.scale(loss).backward()
                        if config["training"].get("gradient_clip") is not None:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["gradient_clip"])
                        scaler.step(optimizer)
                        scaler.update()
                    
                    total_loss += loss.item() * B
                    n_samples += B
                    
                    # Save a sample prediction (first batch only) during eval
                    if (not train) and save_example_path and (not saved_example):
                        os.makedirs(os.path.dirname(save_example_path), exist_ok=True)
                        pred_vis = denorm(pred_mid[0].detach().cpu())
                        gt_vis = denorm(f1[0].detach().cpu())
                        save_image(torch.stack([pred_vis, gt_vis], dim=0), save_example_path, nrow=2)
                        saved_example = True
        
        avg_loss = total_loss / n_samples if n_samples > 0 else 0.0
        avg_fm_loss = total_fm_loss / n_samples if n_samples > 0 and use_cfm else 0.0
        avg_photo_loss = total_photo_loss / n_samples if n_samples > 0 else 0.0
        
        return avg_loss, avg_fm_loss, avg_photo_loss

    epochs = config["training"]["epochs"]
    best = float("inf")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    if is_main:
        os.makedirs(os.path.dirname(args.log_csv), exist_ok=True)
        if not os.path.isfile(args.log_csv):
            with open(args.log_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "train_fm_loss", "train_photo_loss", 
                                "val_loss", "val_fm_loss", "val_photo_loss"])

    for epoch in range(epochs):
        if ddp:
            train_sampler.set_epoch(epoch)
        train_loss, train_fm, train_photo = run_epoch(train_loader, train=True)
        viz_path = None
        if is_main:
            viz_path = os.path.join(args.viz_dir, f"epoch_{epoch+1:03d}.png")
        val_loss, val_fm, val_photo = run_epoch(val_loader, train=False, save_example_path=viz_path)
        if is_main:
            print(f"Epoch {epoch+1}: train_loss={train_loss:.4f} (fm={train_fm:.4f}, photo={train_photo:.4f}) "
                  f"val_loss={val_loss:.4f} (fm={val_fm:.4f}, photo={val_photo:.4f})")
            with open(args.log_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([epoch + 1, train_loss, train_fm, train_photo, 
                               val_loss, val_fm, val_photo])
            ckpt_common = {
                "model_state_dict": model.module.state_dict() if ddp else model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best": best,
                "config": config,
            }
            # Save last
            last_path = os.path.join(args.ckpt_dir, "vimeo_interp_cfm_last_100_rev2.pth")
            torch.save(ckpt_common, last_path)
            # Save best
            if val_loss < best:
                best = val_loss
                best_path = os.path.join(args.ckpt_dir, "vimeo_interp_cfm_best_100_rev2.pth")
                torch.save(ckpt_common, best_path)
                print(f"[checkpoint] Saved best to {best_path}")
            else:
                print(f"[checkpoint] Saved last to {last_path}")

    if ddp:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
