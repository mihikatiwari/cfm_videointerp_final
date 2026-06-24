import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np

from .unet import FlowMatchingUNet


class OTFlowMatchingLoss(nn.Module):
    """
    Optimal Transport Conditional Flow Matching to generate optical flow:
    Learns to generate optical flow fields that transport pixels from I0 to I1
    using straight-line trajectories in the rectified flow formulation
    """

    def __init__(self, config, optical_flow_gt_fn=None):
        super().__init__()
        self.config = config
        self.optical_flow_gt_fn = optical_flow_gt_fn
        self.noise_std = getattr(config.flow_matching, 'noise_std', 1.0)

    def sample_time(self, batch_size, device):
        """Sample time values uniformly in [0, 1]."""
        return torch.rand(batch_size, device=device)

    def sample_noise(self, flow_shape, device):
        """Sample noise from the source distribution p₀."""
        return torch.randn(flow_shape, device=device) * self.noise_std

    def get_interpolated_sample(self, x0, u_gt, t):
        """Get interpolated sample x_t = t * u_gt + (1-t) * x₀"""
        t_expanded = t[:, None, None, None]
        xt = t_expanded * u_gt + (1 - t_expanded) * x0
        return xt

    def get_target_velocity(self, x0, u_gt):
        """Get the target velocity field for OT-CFM: v_t(x|u_gt) = u_gt - x₀"""
        return u_gt - x0

    def compute_optical_flow_gt(self, frame_0, frame_1):
        """Compute ground truth optical flow between two frames."""
        if self.optical_flow_gt_fn is not None:
            return self.optical_flow_gt_fn(frame_0, frame_1)
        else:
            flow = frame_1 - frame_0
            flow_xy = flow[:, :2]
            return flow_xy

    def forward(self, model, frame_0, frame_1, u_gt=None, t=None):
        """Compute OT-CFM loss for optical flow generation."""
        batch_size = frame_0.shape[0]
        device = frame_0.device
        H, W = frame_0.shape[-2:]

        if t is None:
            t = self.sample_time(batch_size, device)

        if u_gt is None:
            u_gt = self.compute_optical_flow_gt(frame_0, frame_1)

        x0 = self.sample_noise((batch_size, 2, H, W), device)
        xt = self.get_interpolated_sample(x0, u_gt, t)
        target_velocity = self.get_target_velocity(x0, u_gt)

        conditioning = torch.cat([frame_0, frame_1], dim=1)
        model_input = torch.cat([conditioning, xt], dim=1)
        pred_velocity = model(model_input, t)

        loss = F.mse_loss(pred_velocity, target_velocity)
        return loss, pred_velocity, target_velocity

    def generate_flow(self, model, frame_0, frame_1, num_steps=1):
        """Generate optical flow using the trained OT-CFM model."""
        batch_size = frame_0.shape[0]
        device = frame_0.device
        H, W = frame_0.shape[-2:]

        x = self.sample_noise((batch_size, 2, H, W), device)
        conditioning = torch.cat([frame_0, frame_1], dim=1)

        t = torch.zeros(batch_size, device=device)
        model_input = torch.cat([conditioning, x], dim=1)
        velocity = model(model_input, t)

        generated_flow = x + velocity * 1.0
        return generated_flow


class OpticalFlowCFM(nn.Module):
    """
    Optical flow generation model using OT-CFM: 
    Generates optical flow fields between frame pairs using conditional flow matching,
    then uses the flow to warp pixels for frame interpolation.
    """

    def __init__(self, config, optical_flow_gt_fn=None):
        super().__init__()
        self.config = config
        self.flow_net = FlowMatchingUNet(config)
        self.flow_loss = OTFlowMatchingLoss(config, optical_flow_gt_fn)

    def forward(self, frame_0, frame_1):
        """Generate optical flow between frame_0 and frame_1."""
        flow = self.flow_loss.generate_flow(self.flow_net, frame_0, frame_1)
        flow = torch.clamp(flow, -30, 30)
        return flow

    def warp_frame(self, source_frame, flow):
        """Warp a frame using the optical flow."""
        B, C, H, W = source_frame.shape

        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=source_frame.device),
            torch.linspace(-1, 1, W, device=source_frame.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=-1)

        flow_norm = flow.permute(0, 2, 3, 1)
        norm_factors = torch.tensor(
            [max((W - 1) / 2, 1e-6), max((H - 1) / 2, 1e-6)],
            device=source_frame.device
        )
        flow_norm = flow_norm / norm_factors
        grid = grid.unsqueeze(0) + flow_norm

        warped = F.grid_sample(source_frame, grid, mode='bilinear',
                              padding_mode='border', align_corners=True)
        return warped

    def interpolate_frame(self, frame_0, frame_1):
        """Generate intermediate frame using optical flow."""
        flow = self.forward(frame_0, frame_1)
        half_flow = flow * 0.5
        interpolated = self.warp_frame(frame_0, half_flow)
        return interpolated

    def compute_loss(self, frame_0, frame_1, u_gt=None):
        """Compute OT-CFM training loss."""
        loss, _, _ = self.flow_loss(self.flow_net, frame_0, frame_1, u_gt)
        return loss
