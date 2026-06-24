#!/usr/bin/env python3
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
    parser.add_argument("--log_csv", default="./logs/vimeo_train_log.csv",
                        help="Path to write epoch-wise train/val losses (CSV).")
    parser.add_argument("--viz_dir", default="./logs/viz",
                        help="Directory to save sample predictions per epoch.")
    parser.add_argument("--ckpt_dir", default="./checkpoints",
                        help="Directory to save checkpoints.")
    args = parser.parse_args()

    config = load_config(args.config)
    cfg_obj = to_obj(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ddp = config["compute"].get("ddp", False)
    if ddp:
        world_size, rank, local_rank = setup_ddp()
        is_main = rank == 0
    else:
        world_size, rank, local_rank = 1, 0, 0
        is_main = True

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

    # Model
    model = OpticalFlowCFM(cfg_obj)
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

    def denorm(t):
        return torch.clamp((t * 0.5) + 0.5, 0.0, 1.0)

    def run_epoch(loader, train=True, save_example_path=None):
        model.train(train)
        total_loss = 0.0
        saved_example = False
        with torch.set_grad_enabled(train):
            for batch_idx, batch in enumerate(loader):
                f0, f1, f2 = [t.to(device) for t in batch]
                # interpolate mid
                with torch.cuda.amp.autocast(enabled=config["compute"]["mixed_precision"]):
                    pred_mid = model.module.interpolate_frame(f0, f2) if ddp else model.interpolate_frame(f0, f2)
                    loss = l1(pred_mid, f1)
                if train:
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    if config["training"].get("gradient_clip") is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["gradient_clip"])
                    scaler.step(optimizer)
                    scaler.update()
                total_loss += loss.item() * f0.size(0)
                # Save a sample prediction (first batch only) during eval
                if (not train) and save_example_path and (not saved_example):
                    os.makedirs(os.path.dirname(save_example_path), exist_ok=True)
                    pred_vis = denorm(pred_mid[0].detach().cpu())
                    gt_vis = denorm(f1[0].detach().cpu())
                    save_image(torch.stack([pred_vis, gt_vis], dim=0), save_example_path, nrow=2)
                    saved_example = True
        return total_loss / len(loader.dataset)

    epochs = config["training"]["epochs"]
    best = float("inf")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    if is_main:
        os.makedirs(os.path.dirname(args.log_csv), exist_ok=True)
        if not os.path.isfile(args.log_csv):
            with open(args.log_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "val_loss"])

    for epoch in range(epochs):
        if ddp:
            train_sampler.set_epoch(epoch)
        train_loss = run_epoch(train_loader, train=True)
        viz_path = None
        if is_main:
            viz_path = os.path.join(args.viz_dir, f"epoch_{epoch+1:03d}.png")
        val_loss = run_epoch(val_loader, train=False, save_example_path=viz_path)
        if is_main:
            print(f"Epoch {epoch+1}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
            with open(args.log_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([epoch + 1, train_loss, val_loss])
            ckpt_common = {
                "model_state_dict": model.module.state_dict() if ddp else model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best": best,
                "config": config,
            }
            # Save last
            last_path = os.path.join(args.ckpt_dir, "vimeo_interp_last.pth")
            torch.save(ckpt_common, last_path)
            # Save best
            if val_loss < best:
                best = val_loss
                best_path = os.path.join(args.ckpt_dir, "vimeo_interp_best.pth")
                torch.save(ckpt_common, best_path)
                print(f"[checkpoint] Saved best to {best_path}")
            else:
                print(f"[checkpoint] Saved last to {last_path}")

    if ddp:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()




    