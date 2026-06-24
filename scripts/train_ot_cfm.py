#!/usr/bin/env python3
"""
Training script for OT-CFM optical flow generation.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
import argparse
from tqdm import tqdm
import wandb
from datetime import datetime

# Import our modules
from src.models.flow_matching import OpticalFlowCFM
from src.data.flying_chairs import create_flying_chairs_loaders


def setup_distributed():
    """Initialize distributed training."""
    if 'WORLD_SIZE' in os.environ:
        # Multi-GPU setup
        world_size = int(os.environ['WORLD_SIZE'])
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ['LOCAL_RANK'])

        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=world_size,
            rank=rank
        )

        torch.cuda.set_device(local_rank)
        return world_size, rank, local_rank
    else:
        # Single GPU setup
        return 1, 0, 0


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Convert to object for easier access
    class Config:
        def __init__(self, **entries):
            for key, value in entries.items():
                if isinstance(value, dict):
                    setattr(self, key, Config(**value))
                else:
                    setattr(self, key, value)

    return Config(**config)


def setup_experiment(config):
    """Setup experiment logging and directories."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = f"{config.project.name}_ot_cfm_{timestamp}"

    # Create directories
    os.makedirs(config.checkpoints_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)
    os.makedirs(config.logs_dir, exist_ok=True)

    # Initialize wandb if enabled
    if config.training.use_wandb:
        wandb.init(
            project=config.project.name,
            name=exp_name,
            config=config.__dict__
        )

    return exp_name


def compute_epe(pred_flow, target_flow):
    """
    Compute End-Point Error (EPE) for optical flow evaluation.

    EPE measures the average Euclidean distance between predicted and ground truth flow vectors.
    """
    # pred_flow, target_flow: (B, 2, H, W)
    diff = pred_flow - target_flow
    # Compute Euclidean distance for each pixel
    epe = torch.sqrt(torch.sum(diff ** 2, dim=1))  # (B, H, W)
    # Average over all pixels and batch
    return epe.mean()


def train_epoch(model, train_loader, optimizer, epoch, config, scaler=None):
    """Train for one epoch."""
    model.train()
    base_model = model.module if hasattr(model, "module") else model
    total_loss = 0.0
    total_epe = 0.0
    valid_batches = 0
    num_batches = len(train_loader)
    use_amp = scaler is not None
    grad_clip = getattr(config.training, 'gradient_clip', None)

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}")

    for batch_idx, batch in enumerate(progress_bar):
        # Move to device
        batch = {k: v.to(config.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

        frame_0 = batch['frame_0']
        frame_1 = batch['frame_1']
        flow_gt = batch['flow_gt']

        # Forward pass with mixed precision if enabled
        optimizer.zero_grad()
        if use_amp:
            with autocast():
                loss = base_model.compute_loss(frame_0, frame_1, flow_gt)
            if not torch.isfinite(loss):
                continue  # skip bad batch
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss = base_model.compute_loss(frame_0, frame_1, flow_gt)
            if not torch.isfinite(loss):
                continue  # skip bad batch
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        # Compute EPE for monitoring
        with torch.no_grad():
            pred_flow = model(frame_0, frame_1)
            epe = compute_epe(pred_flow, flow_gt)

        total_loss += loss.item()
        total_epe += epe.item()
        valid_batches += 1

        # Update progress bar
        progress_bar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'epe': f"{epe.item():.4f}",
            'avg_loss': f"{total_loss/(batch_idx+1):.4f}",
            'avg_epe': f"{total_epe/(batch_idx+1):.4f}"
        })

        # Log to wandb
        if (
            getattr(config, "is_main", True)
            and config.training.use_wandb
            and batch_idx % config.training.log_freq == 0
            and valid_batches > 0
        ):
            wandb.log({
                'train/loss': loss.item(),
                'train/epe': epe.item(),
                'train/avg_loss': total_loss/(batch_idx+1),
                'train/avg_epe': total_epe/(batch_idx+1),
                'epoch': epoch,
                'step': epoch * num_batches + batch_idx
            })

    if valid_batches == 0:
        avg_loss = float('nan')
        avg_epe = float('nan')
    else:
        avg_loss = total_loss / valid_batches
        avg_epe = total_epe / valid_batches
    return avg_loss, avg_epe, valid_batches


def validate_epoch(model, val_loader, epoch, config):
    """Validate for one epoch."""
    model.eval()
    base_model = model.module if hasattr(model, "module") else model
    total_loss = 0.0
    total_epe = 0.0
    valid_batches = 0
    num_batches = len(val_loader)
    use_amp = getattr(config.compute, 'mixed_precision', False)

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Validation {epoch+1}"):
            # Move to device
            batch = {k: v.to(config.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

            frame_0 = batch['frame_0']
            frame_1 = batch['frame_1']
            flow_gt = batch['flow_gt']

            # Compute loss and predictions with mixed precision if enabled
            if use_amp:
                with autocast():
                    loss = base_model.compute_loss(frame_0, frame_1, flow_gt)
                    pred_flow = model(frame_0, frame_1)
            else:
                loss = base_model.compute_loss(frame_0, frame_1, flow_gt)
                pred_flow = model(frame_0, frame_1)
            if not torch.isfinite(loss):
                continue
            epe = compute_epe(pred_flow, flow_gt)

            total_loss += loss.item()
            total_epe += epe.item()
            valid_batches += 1

    if valid_batches == 0:
        avg_loss = float('nan')
        avg_epe = float('nan')
    else:
        avg_loss = total_loss / valid_batches
        avg_epe = total_epe / valid_batches

    metrics = {
        'loss': avg_loss,
        'epe': avg_epe
    }

    # Log to wandb
    if getattr(config, "is_main", True) and config.training.use_wandb:
        wandb.log({
            **{f'val/{k}': v for k, v in metrics.items()},
            'epoch': epoch
        })

    return metrics


def save_checkpoint(model, optimizer, scheduler, epoch, metrics, config, exp_name, scaler=None):
    """Save model checkpoint."""
    def config_to_dict(cfg):
        # Recursively convert SimpleNamespace-like config objects to plain dicts
        if isinstance(cfg, dict):
            return {k: config_to_dict(v) for k, v in cfg.items()}
        if hasattr(cfg, "__dict__"):
            return {k: config_to_dict(v) for k, v in cfg.__dict__.items()}
        return cfg

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'scaler_state_dict': scaler.state_dict() if scaler else None,
        'metrics': metrics,
        'config': config_to_dict(config)
    }

    checkpoint_path = os.path.join(config.checkpoints_dir, f'{exp_name}_epoch_{epoch+1}.pth')
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved: {checkpoint_path}")


def main_worker(rank, world_size, args):
    """Main worker function for distributed training."""
    # Setup distributed training
    if world_size > 1:
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '12355'
        os.environ['WORLD_SIZE'] = str(world_size)
        os.environ['RANK'] = str(rank)
        os.environ['LOCAL_RANK'] = str(rank)

    world_size_actual, rank_actual, local_rank = setup_distributed()

    # Load configuration
    config = load_config(args.config)

    # Add computed paths
    config.checkpoints_dir = './checkpoints'
    config.results_dir = './results'
    config.logs_dir = './logs'
    config.training.use_wandb = os.environ.get('WANDB_MODE', 'online') != 'disabled'
    # Mark main process for logging
    config.is_main = (rank_actual == 0)

    # Setup experiment (only on rank 0)
    exp_name = None
    if rank_actual == 0:
        exp_name = setup_experiment(config)

    # Broadcast exp_name to all processes
    if world_size_actual > 1:
        exp_name = [exp_name]  # Make it a list to broadcast
        dist.broadcast_object_list(exp_name, src=0)
        exp_name = exp_name[0]

    # Set device
    config.device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    if rank_actual == 0:
        print(f"Using distributed training with {world_size_actual} GPUs")
        print(f"Local rank {rank_actual}, device: {config.device}")

    # Create data loaders
    if rank_actual == 0:
        print("Creating FlyingChairs data loaders...")
    data_loaders = create_flying_chairs_loaders(
        config,
        distributed=(world_size_actual > 1),
        rank=rank_actual,
        world_size=world_size_actual
    )

    # Create model
    if rank_actual == 0:
        print("Creating OT-CFM model...")
    model = OpticalFlowCFM(config).to(config.device)

    # Wrap model with DDP if using multiple GPUs
    if world_size_actual > 1:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False
        )

    # Count parameters (only on rank 0)
    if rank_actual == 0:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.training.lr,
        weight_decay=config.training.weight_decay
    )

    # Create scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.training.epochs,
        eta_min=config.training.lr * 0.01
    )

    # Create GradScaler for mixed precision training
    use_mixed_precision = getattr(config.compute, 'mixed_precision', False)
    scaler = GradScaler() if use_mixed_precision else None
    if rank_actual == 0 and use_mixed_precision:
        print("Mixed precision training enabled")

    # Resume from checkpoint if specified (only on rank 0, then broadcast)
    start_epoch = 0
    if args.resume and rank_actual == 0:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and checkpoint.get('scheduler_state_dict'):
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if scaler and checkpoint.get('scaler_state_dict'):
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1

    # Broadcast start_epoch to all processes
    if world_size_actual > 1:
        start_epoch_list = [start_epoch]
        dist.broadcast_object_list(start_epoch_list, src=0)
        start_epoch = start_epoch_list[0]

    # Training loop
    if rank_actual == 0:
        print("Starting OT-CFM training...")
    best_epe = float('inf')

    for epoch in range(start_epoch, config.training.epochs):
        # Set epoch for distributed sampler
        if world_size_actual > 1:
            data_loaders['train'].sampler.set_epoch(epoch)

        # Train
        train_loss, train_epe, train_valid_batches = train_epoch(model, data_loaders['train'], optimizer, epoch, config, scaler)

        # Validate
        if epoch % config.training.val_freq == 0:
            val_metrics = validate_epoch(model, data_loaders['val'], epoch, config)
            val_epe = val_metrics['epe']

            if rank_actual == 0:
                print(f"Epoch {epoch+1} - Train Loss: {train_loss:.4f}, Train EPE: {train_epe:.4f}")
                print(f"Epoch {epoch+1} - Val Loss: {val_metrics['loss']:.4f}, Val EPE: {val_metrics['epe']:.4f}")

                # Save best model (based on EPE)
                if val_epe < best_epe:
                    best_epe = val_epe
                    save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, config, f"{exp_name}_best", scaler)

        # Save regular checkpoint (only on rank 0)
        if rank_actual == 0 and (epoch + 1) % config.training.save_freq == 0:
            save_checkpoint(model, optimizer, scheduler, epoch,
                          {'loss': train_loss, 'epe': train_epe}, config, exp_name, scaler)

        # Update learning rate
        if scheduler and train_valid_batches > 0:
            scheduler.step()

    if rank_actual == 0:
        print("Training completed!")

        # Final evaluation
        print("Running final evaluation...")
        final_metrics = validate_epoch(model, data_loaders['val'], config.training.epochs, config)
        print(f"Final validation metrics: {final_metrics}")

        # Save final model
        save_checkpoint(model, optimizer, scheduler, config.training.epochs-1, final_metrics, config, f"{exp_name}_final", scaler)

        print("OT-CFM training completed successfully!")
        print(f"Best validation EPE: {best_epe:.4f}")

    # Cleanup distributed training
    cleanup_distributed()


def main():
    parser = argparse.ArgumentParser(description='Train OT-CFM Optical Flow Model')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    args = parser.parse_args()

    # Check if running with torchrun (distributed)
    if 'WORLD_SIZE' in os.environ:
        world_size = int(os.environ['WORLD_SIZE'])
        rank = int(os.environ['RANK'])
        main_worker(rank, world_size, args)
    else:
        # Single GPU training
        main_worker(0, 1, args)


if __name__ == '__main__':
    main()
