"""
Utility for estimating optical flow between frames.
Used to generate pseudo-ground-truth flow for CFM training.
"""
import torch
import torch.nn.functional as F
import numpy as np


class SimpleFlowEstimator:
    """
    Simple optical flow estimator using frame differences and gradient-based methods.
    This is a fallback when RAFT or other advanced methods are not available.
    """
    
    def __init__(self, device='cuda'):
        self.device = device
    
    def __call__(self, frame_0, frame_1):
        """
        Estimate optical flow between two frames using a simple gradient-based method.
        
        Args:
            frame_0: First frame, shape (B, C, H, W) in [-1, 1]
            frame_1: Second frame, shape (B, C, H, W) in [-1, 1]
        
        Returns:
            Flow field, shape (B, 2, H, W) in pixel coordinates
        """
        B, C, H, W = frame_0.shape
        # Use the device of the input frames (handles DDP correctly)
        device = frame_0.device
        
        # Convert to grayscale for flow estimation
        if C == 3:
            # RGB to grayscale: 0.299*R + 0.587*G + 0.114*B
            gray_0 = (0.299 * frame_0[:, 0] + 0.587 * frame_0[:, 1] + 0.114 * frame_0[:, 2]).unsqueeze(1)
            gray_1 = (0.299 * frame_1[:, 0] + 0.587 * frame_1[:, 1] + 0.114 * frame_1[:, 2]).unsqueeze(1)
        else:
            gray_0 = frame_0
            gray_1 = frame_1
        
        # Simple flow estimation using image gradients
        # Use central differences for gradients
        kernel_x = torch.tensor([[-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 1, 3)
        kernel_y = torch.tensor([[-1], [0], [1]], dtype=torch.float32, device=device).view(1, 1, 3, 1)
        
        # Compute spatial gradients
        Ix = F.conv2d(gray_0, kernel_x, padding=(0, 1))
        Iy = F.conv2d(gray_0, kernel_y, padding=(1, 0))
        
        # Temporal gradient
        It = gray_1 - gray_0
        
        # Lucas-Kanade style: solve Ix*u + Iy*v = -It
        # Use a local window for more robust estimation
        window_size = 5
        padding = window_size // 2
        
        # Create averaging kernel for local window
        avg_kernel = torch.ones(1, 1, window_size, window_size, dtype=torch.float32, device=device) / (window_size * window_size)
        
        # Average gradients over local window for robustness
        Ix_avg = F.conv2d(Ix, avg_kernel, padding=padding)
        Iy_avg = F.conv2d(Iy, avg_kernel, padding=padding)
        It_avg = F.conv2d(It, avg_kernel, padding=padding)
        
        # Lucas-Kanade: solve Ix*u + Iy*v = -It
        denominator = Ix_avg**2 + Iy_avg**2 + 1e-6
        
        # Flow components
        u = -Ix_avg * It_avg / denominator
        v = -Iy_avg * It_avg / denominator
        
        # Stack into (B, 2, H, W) format
        flow = torch.stack([u.squeeze(1), v.squeeze(1)], dim=1)
        
        # Apply additional smoothing to reduce noise
        kernel_size = 7
        padding_smooth = kernel_size // 2
        gaussian_kernel = torch.tensor([
            [1, 4, 7, 10, 7, 4, 1],
            [4, 16, 26, 32, 26, 16, 4],
            [7, 26, 41, 50, 41, 26, 7],
            [10, 32, 50, 60, 50, 32, 10],
            [7, 26, 41, 50, 41, 26, 7],
            [4, 16, 26, 32, 26, 16, 4],
            [1, 4, 7, 10, 7, 4, 1]
        ], dtype=torch.float32, device=device)
        gaussian_kernel = gaussian_kernel / gaussian_kernel.sum()
        gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)
        
        # Apply smoothing to each flow component
        for b in range(flow.shape[0]):
            for c in range(flow.shape[1]):
                flow_component = flow[b, c:c+1, :, :].unsqueeze(0)
                flow_smooth = F.conv2d(flow_component, gaussian_kernel, padding=padding_smooth)
                flow[b, c, :, :] = flow_smooth.squeeze()
        
        # Scale up flow to make it more significant (simple estimator tends to underestimate)
        # This helps the model learn meaningful flow rather than canceling noise
        flow = flow * 2.0
        
        # Clip flow to reasonable range
        flow = torch.clamp(flow, -30, 30)
        
        return flow


class RAFTFlowEstimator:
    """
    RAFT-based optical flow estimator for high-quality pseudo-GT flow.
    Requires: pip install git+https://github.com/princeton-vl/RAFT.git
    """
    
    def __init__(self, device='cuda', model_path=None):
        """
        Initialize RAFT flow estimator.
        
        Args:
            device: Device to run on
            model_path: Path to RAFT checkpoint. If None, tries to download.
        """
        self.device = device
        self.use_torchvision = False
        
        # First, try torchvision's RAFT (easiest - auto-downloads weights)
        try:
            from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
            self.use_torchvision = True
            self.raft_small = raft_small
            self.Raft_Small_Weights = Raft_Small_Weights
            print("✅ Using torchvision's RAFT (auto-downloads weights)")
        except ImportError:
            # Fallback to original RAFT repository
            try:
                import sys
                import os
                
                # Try adding RAFT to path (common locations)
                current_file = os.path.abspath(__file__)
                project_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
                
                raft_paths = [
                    os.path.join(project_dir, "RAFT"),
                    os.path.join(os.path.dirname(project_dir), "RAFT"),
                    os.path.expanduser("~/RAFT"),
                    os.path.expanduser("~/raft"),
                    "./RAFT",
                    "./raft",
                    "../RAFT",
                    "../raft",
                ]
                
                raft_path = None
                for path in raft_paths:
                    abs_path = os.path.abspath(path)
                    if os.path.exists(abs_path) and os.path.exists(os.path.join(abs_path, "core", "raft.py")):
                        if abs_path not in sys.path:
                            sys.path.insert(0, abs_path)
                        raft_path = abs_path
                        break
                
                if raft_path is None:
                    raise ImportError(
                        "Could not find RAFT directory. "
                        "Options:\n"
                        "  1. Install torchvision: pip install torchvision (recommended)\n"
                        "  2. Or clone RAFT: git clone https://github.com/princeton-vl/RAFT.git"
                    )
                
                # Import from RAFT repository
                from core.raft import RAFT
                self.RAFT = RAFT
                try:
                    from utils.utils import load_pretrained
                    self.load_pretrained = load_pretrained
                except:
                    self.load_pretrained = None
                print(f"✅ Using RAFT from {raft_path}")
            except ImportError as e:
                raise ImportError(
                    f"RAFT not found: {e}\n"
                    "To use RAFT:\n"
                    "  1. Install torchvision: pip install torchvision (easiest, auto-downloads weights)\n"
                    "  2. Or clone RAFT: git clone https://github.com/princeton-vl/RAFT.git"
                )
        
        # Load RAFT model
        if self.use_torchvision:
            # Use torchvision's RAFT (auto-downloads weights)
            weights = self.Raft_Small_Weights.DEFAULT
            self.model = self.raft_small(weights=weights)
            self.model = self.model.to(device)
            self.model.eval()
        else:
            # Use original RAFT repository
            self.model = self.RAFT()
            
            # Try to load pretrained weights
            if model_path is None:
                # Try to find pretrained weights in common locations
                import os
                possible_paths = [
                    os.path.join(os.path.expanduser("~"), "RAFT", "models", "raft-small.pth"),
                    os.path.join(os.path.expanduser("~"), "RAFT", "models", "raft.pth"),
                    os.path.join(".", "RAFT", "models", "raft-small.pth"),
                    os.path.join(".", "RAFT", "models", "raft.pth"),
                    os.path.join("..", "RAFT", "models", "raft-small.pth"),
                    os.path.join("..", "RAFT", "models", "raft.pth"),
                ]
                
                model_path = None
                for path in possible_paths:
                    if os.path.exists(path):
                        model_path = path
                        break
            
            if model_path is not None and os.path.exists(model_path):
                try:
                    checkpoint = torch.load(model_path, map_location=device)
                    # Handle different checkpoint formats
                    if isinstance(checkpoint, dict):
                        if 'model' in checkpoint:
                            self.model.load_state_dict(checkpoint['model'])
                        elif 'state_dict' in checkpoint:
                            self.model.load_state_dict(checkpoint['state_dict'])
                        else:
                            self.model.load_state_dict(checkpoint)
                    else:
                        self.model.load_state_dict(checkpoint)
                    print(f"✅ Loaded RAFT weights from {model_path}")
                except Exception as e:
                    print(f"⚠️  Warning: Could not load RAFT weights from {model_path}: {e}")
                    print("   Using random weights (will not work well!)")
            else:
                if self.load_pretrained is not None:
                    try:
                        self.model = self.load_pretrained(self.model)
                        print("✅ Loaded RAFT pretrained weights")
                    except Exception as e:
                        print(f"⚠️  Warning: Could not load pretrained RAFT: {e}")
                        print("   Using random weights (will not work well!)")
                else:
                    print("⚠️  Warning: No RAFT weights found. Using random weights (will not work well!)")
                    print("   Install torchvision for auto-download: pip install torchvision")
            
            self.model = self.model.to(device)
            self.model.eval()
    
    def __call__(self, frame_0, frame_1):
        """
        Estimate optical flow using RAFT.
        
        Args:
            frame_0: First frame, shape (B, C, H, W) in [-1, 1]
            frame_1: Second frame, shape (B, C, H, W) in [-1, 1]
        
        Returns:
            Flow field, shape (B, 2, H, W) in pixel coordinates
        """
        device = frame_0.device
        B, C, H, W = frame_0.shape
        
        # Convert from [-1, 1] to [0, 1] for RAFT
        f0_norm = (frame_0 + 1.0) / 2.0
        f1_norm = (frame_1 + 1.0) / 2.0
        
        # RAFT expects [0, 255] range, so multiply by 255
        f0_raft = f0_norm * 255.0
        f1_raft = f1_norm * 255.0
        
        with torch.no_grad():
            if self.use_torchvision:
                # torchvision RAFT API
                flow_output = self.model(f0_raft, f1_raft)
                # torchvision returns a list of flows, use the last one
                if isinstance(flow_output, (list, tuple)):
                    flow = flow_output[-1]
                else:
                    flow = flow_output
            else:
                # Original RAFT API
                flow_output = self.model(f0_raft, f1_raft, iters=20, test_mode=True)
                if isinstance(flow_output, (list, tuple)):
                    flow = flow_output[-1]  # Use final iteration
                else:
                    flow = flow_output  # Single output
        
        # Flow is already in (B, 2, H, W) format
        # Clip to reasonable range
        flow = torch.clamp(flow, -50, 50)
        
        return flow


def create_flow_estimator(config=None, device='cuda', use_raft=True):
    """
    Create a flow estimator. Tries to use RAFT if available, otherwise falls back to simple method.
    
    Args:
        config: Optional config object
        device: Device to run on
        use_raft: If True, try to use RAFT. If False or RAFT unavailable, use simple estimator.
    
    Returns:
        Tuple of (flow estimator callable, estimator_type string)
        estimator_type is either "RAFT" or "simple"
    """
    if use_raft:
        try:
            # Try to create RAFT estimator
            estimator = RAFTFlowEstimator(device=device)
            return estimator, "RAFT"
        except ImportError as e:
            # Don't print here - let caller handle messaging
            pass
        except Exception as e:
            # Don't print here - let caller handle messaging
            pass
    
    # Fallback to simple estimator
    return SimpleFlowEstimator(device=device), "simple"
