#!/usr/bin/env python3
"""
Demo script for OT-CFM optical flow generation.
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models.flow_matching import OTFlowMatchingLoss, OpticalFlowCFM
from models.unet import FlowMatchingUNet
import yaml


def load_config():
    """Load configuration from YAML file."""
    config_path = Path(__file__).parent.parent / 'configs' / 'default.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Convert to dot-accessible object
    from types import SimpleNamespace
    def dict_to_namespace(d):
        for k, v in d.items():
            if isinstance(v, dict):
                d[k] = dict_to_namespace(v)
        return SimpleNamespace(**d)

    return dict_to_namespace(config)


def create_dummy_data(batch_size=2, height=64, width=64):
    """Create dummy frame pairs and optical flow for demonstration."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create dummy frames (simple moving pattern)
    frame_0 = torch.randn(batch_size, 3, height, width, device=device)
    # Simulate motion: shift frame_0 slightly to create frame_1
    shift_x, shift_y = 2, 1  # pixels to shift
    frame_1 = torch.roll(frame_0, shifts=(-shift_y, -shift_x), dims=(-2, -1))

    # Create dummy ground truth optical flow (constant flow field)
    flow_gt = torch.zeros(batch_size, 2, height, width, device=device)
    flow_gt[:, 0, :, :] = shift_x / width * 2  # Normalize to [-1, 1] range
    flow_gt[:, 1, :, :] = shift_y / height * 2

    return frame_0, frame_1, flow_gt


def demo_ot_cfm_loss():
    """Demonstrate the OT-CFM loss computation."""
    print("=== OT-CFM Loss Demo ===")

    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create model and loss
    model = FlowMatchingUNet(config).to(device)
    loss_fn = OTFlowMatchingLoss(config)

    # Create dummy data
    frame_0, frame_1, flow_gt = create_dummy_data()

    print(f"Frame shapes: {frame_0.shape}")
    print(f"Flow GT shape: {flow_gt.shape}")

    # Compute loss
    loss, pred_velocity, target_velocity = loss_fn(model, frame_0, frame_1, flow_gt)

    print(f"OT-CFM Loss: {loss.item():.4f}")
    print(f"Predicted velocity shape: {pred_velocity.shape}")
    print(f"Target velocity shape: {target_velocity.shape}")
    print()


def demo_optical_flow_generation():
    """Demonstrate optical flow generation using OT-CFM."""
    print("=== Optical Flow Generation Demo ===")

    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create OT-CFM model
    flow_model = OpticalFlowCFM(config).to(device)

    # Create dummy data
    frame_0, frame_1, flow_gt = create_dummy_data()

    # Generate optical flow
    with torch.no_grad():
        generated_flow = flow_model(frame_0, frame_1)

    print(f"Generated flow shape: {generated_flow.shape}")
    print(f"Generated flow range: [{generated_flow.min().item():.4f}, {generated_flow.max().item():.4f}]")

    # Compare with ground truth
    flow_error = torch.mean((generated_flow - flow_gt)**2)
    print(f"Flow MSE vs GT: {flow_error.item():.4f}")
    print()


def demo_frame_interpolation():
    """Demonstrate video frame interpolation using OT-CFM."""
    print("=== Frame Interpolation Demo ===")

    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create OT-CFM model
    flow_model = OpticalFlowCFM(config).to(device)

    # Create dummy data
    frame_0, frame_1, flow_gt = create_dummy_data()

    # Generate intermediate frame
    with torch.no_grad():
        interpolated = flow_model.interpolate_frame(frame_0, frame_1)

    print(f"Original frame shape: {frame_0.shape}")
    print(f"Interpolated frame shape: {interpolated.shape}")

    # Compute reconstruction quality
    # For a perfect model, interpolated frame should be close to average of frame_0 and frame_1
    target_mid = (frame_0 + frame_1) / 2
    interpolation_error = torch.mean((interpolated - target_mid)**2)
    print(f"Interpolation MSE: {interpolation_error.item():.4f}")
    print()


def demo_training_step():
    """Demonstrate a training step with OT-CFM."""
    print("=== Training Step Demo ===")

    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create model and optimizer
    flow_model = OpticalFlowCFM(config).to(device)
    optimizer = torch.optim.Adam(flow_model.parameters(), lr=1e-4)

    # Create dummy data
    frame_0, frame_1, flow_gt = create_dummy_data()

    # Training step
    optimizer.zero_grad()
    loss = flow_model.compute_loss(frame_0, frame_1, flow_gt)
    loss.backward()
    optimizer.step()

    print(f"Training loss: {loss.item():.4f}")
    print("Training step completed!\n")


if __name__ == "__main__":
    print("Optimal Transport Conditional Flow Matching (OT-CFM) Demo")
    print("=" * 60)

    # Run all demos
    demo_ot_cfm_loss()
    demo_optical_flow_generation()
    demo_frame_interpolation()
    demo_training_step()

    print("Demo completed! The OT-CFM implementation is ready to use.")
    print("\nKey features:")
    print("- Generates optical flow fields instead of pixel values")
    print("- Uses straight-line trajectories (efficient 1-step inference)")
    print("- Conditions on frame pairs for boundary-value problem")
    print("- Optimal Transport formulation ensures direct transport plans")
