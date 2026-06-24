import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyArrowPatch
import cv2
from PIL import Image
import os
from tqdm import tqdm
import argparse


class VideoInterpolatorVisualizer:
    """
    To visualize VFI results. 
    """

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()

    def tensor_to_image(self, tensor):
        """Convert tensor to PIL Image."""
        # Denormalize from [-1, 1] to [0, 1]
        img = (tensor + 1) / 2
        img = torch.clamp(img, 0, 1)

        # Convert to numpy and PIL
        img_np = img.permute(1, 2, 0).cpu().numpy()
        img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
        return img_pil

    def create_vector_field_visualization(self, frame_prev, frame_next, scale=10, step=8):
        """
        Create vector field visualization showing learned motion trajectories.

        Args:
            frame_prev: Previous frame tensor (C, H, W)
            frame_next: Next frame tensor (C, H, W)
            scale: Scaling factor for vector arrows
            step: Step size for sampling vectors (lower = denser field)
        """
        with torch.no_grad():
            model_input = torch.cat([frame_prev, frame_next], dim=0).unsqueeze(0).to(self.device)
            t = torch.tensor([0.5]).to(self.device)

            velocity_field = self.model.velocity_net(model_input, t)
            velocity_field = velocity_field.squeeze().cpu().numpy()

        # Image dimensions
        h, w = frame_prev.shape[1:3]

        # Create meshgrid for vector positions
        y_coords, x_coords = np.mgrid[step//2:h:step, step//2:w:step]

        # Velocity components
        vx = velocity_field[0]
        vy = velocity_field[1]

        # Get velocities at grid points
        vx_sampled = vx[y_coords, x_coords]
        vy_sampled = vy[y_coords, x_coords]

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))

        # First frame = background
        frame_img = self.tensor_to_image(frame_prev)
        ax.imshow(frame_img, alpha=0.7)

        # Plot vectors
        ax.quiver(x_coords, y_coords, vx_sampled, vy_sampled,
                 angles='xy', scale_units='xy', scale=1/scale,
                 color='red', alpha=0.8, width=0.002, headwidth=3)

        ax.set_title('Learned Velocity Field (Flow Matching)', fontsize=14)
        ax.axis('off')

        return fig

    def create_temporal_sequence(self, frame_prev, frame_next, num_frames=8):
        """
        Generate intermediate frames for temporal smoothness analysis.

        Args:
            frame_prev: Previous frame tensor (C, H, W)
            frame_next: Next frame tensor (C, H, W)
            num_frames: Number of intermediate frames to generate
        """
        frames = []

        with torch.no_grad():
            for i in range(num_frames + 2): 
                t = i / (num_frames + 1)

                if t == 0:
                    frame = frame_prev
                elif t == 1:
                    frame = frame_next
                else:
                    # Generate intermediate frame
                    frame = self.model.integrate_flow(
                        frame_prev.unsqueeze(0).to(self.device),
                        frame_next.unsqueeze(0).to(self.device),
                        t_start=0.0, t_end=t, num_steps=50
                    ).squeeze()

                frames.append(frame)

        return frames

    def create_comparison_grid(self, frame_prev, frame_next, frame_gt, frame_pred,
                             frame_raft=None, frame_film=None):
        """
        Create side-by-side comparison grid.

        Args:
            frame_prev: Previous frame
            frame_next: Next frame
            frame_gt: Ground truth intermediate frame
            frame_pred: Our prediction
            frame_raft: RAFT prediction (optional)
            frame_film: FILM prediction (optional)
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        frames = [
            ('Frame t-1', frame_prev),
            ('Ground Truth (t)', frame_gt),
            ('Frame t+1', frame_next),
            ('Flow Matching', frame_pred),
            ('RAFT' if frame_raft is not None else 'N/A', frame_raft if frame_raft is not None else torch.zeros_like(frame_pred)),
            ('FILM' if frame_film is not None else 'N/A', frame_film if frame_film is not None else torch.zeros_like(frame_pred))
        ]

        for i, (title, frame) in enumerate(frames):
            row, col = i // 3, i % 3
            ax = axes[row, col]

            if frame is not None:
                img = self.tensor_to_image(frame)
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)

            ax.set_title(title, fontsize=12)
            ax.axis('off')

        plt.tight_layout()
        return fig

    def create_slow_motion_video(self, frames, output_path, fps=10):
        """
        Create slow-motion video for temporal smoothness analysis.

        Args:
            frames: List of frame tensors
            output_path: Path to save video
            fps: Frames per second for playback
        """
        if not frames:
            return

        # Convert frames ->  images
        frame_images = []
        for frame in frames:
            img = self.tensor_to_image(frame)
            frame_images.append(np.array(img))

        # Create video
        height, width = frame_images[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        for img in frame_images:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            video.write(img_bgr)

        video.release()
        print(f"Slowmo vid saved to {output_path}")

    def analyze_temporal_consistency(self, frames, window_size=3):
        """
        Analyze temporal consistency by computing frame differences.

        Args:
            frames: List of consecutive frames
            window_size: Window size for difference computation

        Returns:
            List of consistency scores
        """
        consistency_scores = []

        for i in range(len(frames) - window_size + 1):
            window_frames = frames[i:i+window_size]

            # Compute avg diffs between consecutive frames in window
            total_diff = 0
            for j in range(len(window_frames) - 1):
                diff = F.mse_loss(window_frames[j], window_frames[j+1]).item()
                total_diff += diff

            avg_diff = total_diff / (len(window_frames) - 1)
            consistency_scores.append(avg_diff)

        return consistency_scores

    def create_error_map(self, pred_frame, gt_frame):
        """
        Create error map visualization showing pixel-wise differences.

        Args:
            pred_frame: Predicted frame
            gt_frame: Ground truth frame
        """
        # Compute abs diff
        diff = torch.abs(pred_frame - gt_frame).mean(dim=0)

        # Normalize to [0, 1]
        diff = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)

        # Create heatmap
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Original frames side by side
        ax1.imshow(self.tensor_to_image(pred_frame))
        ax1.set_title('Prediction')
        ax1.axis('off')

        # Error heatmap
        heatmap = ax2.imshow(diff.cpu().numpy(), cmap='hot', alpha=0.7)
        ax2.imshow(self.tensor_to_image(gt_frame), alpha=0.3)
        ax2.set_title('Error Map (brighter = higher error)')
        ax2.axis('off')

        # Add colorbar
        plt.colorbar(heatmap, ax=ax2, shrink=0.8)

        return fig

    def create_demo_video(self, sample_frames, output_dir='./results/demos'):
        """
        Create demo video with all visualizations

        Args:
            sample_frames: List of (frame_prev, frame_next, frame_gt) tuples
        """
        os.makedirs(output_dir, exist_ok=True)

        print("Creating demo visualizations...")

        for i, (frame_prev, frame_next, frame_gt) in enumerate(tqdm(sample_frames)):
            # Generate prediction
            with torch.no_grad():
                frame_pred = self.model(frame_prev.unsqueeze(0).to(self.device),
                                      frame_next.unsqueeze(0).to(self.device)).squeeze()

            # 1. Vector field visualization
            fig_vector = self.create_vector_field_visualization(frame_prev, frame_next)
            fig_vector.savefig(f'{output_dir}/sample_{i:03d}_vector_field.png', dpi=150, bbox_inches='tight')
            plt.close(fig_vector)

            # 2. Comparison grid
            fig_compare = self.create_comparison_grid(frame_prev, frame_next, frame_gt, frame_pred)
            fig_compare.savefig(f'{output_dir}/sample_{i:03d}_comparison.png', dpi=150, bbox_inches='tight')
            plt.close(fig_compare)

            # 3. Error map
            fig_error = self.create_error_map(frame_pred, frame_gt)
            fig_error.savefig(f'{output_dir}/sample_{i:03d}_error_map.png', dpi=150, bbox_inches='tight')
            plt.close(fig_error)

            # 4. Temporal sequence analysis
            temporal_frames = self.create_temporal_sequence(frame_prev, frame_next, num_frames=8)
            self.create_slow_motion_video(temporal_frames, f'{output_dir}/sample_{i:03d}_slow_motion.mp4', fps=5)

        print(f"Demo visualizations saved to {output_dir}")


if __name__ == '__main__':
    from src.models.flow_matching import VideoFrameInterpolator
    import yaml

    with open('configs/default.yaml', 'r') as f:
        config = yaml.safe_load(f)

    class Config:
        def __init__(self, **entries):
            for key, value in entries.items():
                if isinstance(value, dict):
                    setattr(self, key, Config(**value))
                else:
                    setattr(self, key, value)

    config = Config(**config)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')