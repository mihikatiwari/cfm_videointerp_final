import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np
import glob
import random


class FlyingChairsDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None,
                 image_size=(384, 512), augment=False, val_ratio=0.1,
                 max_samples=None, verify_files=True):
        """
        Args:
            root_dir: Path to FlyingChairs dataset
            split: 'train' or 'val'
            transform: Optional transform to be applied to images
            image_size: Target image size (H, W)
            augment: Whether to apply data augmentation
            val_ratio: Ratio of data to use for validation (if no split file exists)
            max_samples: Optional cap on number of samples (for quick tests/debug)
            verify_files: If False, skip per-file open/verify to speed startup
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.image_size = image_size
        self.augment = augment and (split == 'train')
        self.max_samples = max_samples
        self.verify_files = verify_files
        
        # Load samples
        all_samples = self._load_samples(val_ratio)
        
        # Filter out samples with missing files
        data_dir = self._find_data_dir()
        self.samples = []
        skipped = 0
        for flow_file in all_samples:
            if self.verify_files:
                if self._verify_sample_files(flow_file, data_dir):
                    self.samples.append(flow_file)
                else:
                    skipped += 1
            else:
                base_name = os.path.basename(flow_file).replace('_flow.flo', '')
                img1_file = os.path.join(data_dir, f'{base_name}_img1.ppm')
                img2_file = os.path.join(data_dir, f'{base_name}_img2.ppm')
                if os.path.exists(flow_file) and os.path.exists(img1_file) and os.path.exists(img2_file):
                    self.samples.append(flow_file)
                else:
                    skipped += 1
        
        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"No valid samples found in {root_dir}. "
                "Expected structure: data/XXXXX_img1.ppm, XXXXX_img2.ppm, XXXXX_flow.flo"
            )
        
        if skipped > 0:
            print(f"Warning: Skipped {skipped} samples with missing files")
        
        if self.max_samples is not None:
            self.samples = self.samples[: self.max_samples]
            print(f"FlyingChairs {split}: capped to {len(self.samples)} samples (max_samples={self.max_samples})")
        else:
            print(f"FlyingChairs {split}: {len(self.samples)} valid samples")

    def _load_samples(self, val_ratio):
        """Load list of sample files with train/val split."""
        # Find data directory
        data_dir = self._find_data_dir()
        if data_dir is None:
            return []
        
        # Find all flow files
        flow_files = sorted(glob.glob(os.path.join(data_dir, '*_flow.flo')))
        
        if len(flow_files) == 0:
            return []
        
        split_file = os.path.join(self.root_dir, 'FlyingChairs_train_val.txt')
        
        if os.path.exists(split_file):
            return self._load_with_split_file(flow_files, split_file)
        else:
            return self._create_split(flow_files, val_ratio)
    
    def _find_data_dir(self):
        """Find the data directory containing the images and flow files."""
        possible_dirs = [
            os.path.join(self.root_dir, 'data'),
            os.path.join(self.root_dir, 'FlyingChairs_release', 'data'),
            self.root_dir,
        ]
        
        for d in possible_dirs:
            if os.path.exists(d):
                if glob.glob(os.path.join(d, '*_flow.flo')):
                    return d
        
        return None
    
    def _load_with_split_file(self, flow_files, split_file):
        """Load samples using the official split file."""
        #(1 = train, 2 = val)
        with open(split_file, 'r') as f:
            split_labels = [int(x.strip()) for x in f.readlines()]
        
        target_label = 1 if self.split == 'train' else 2
        
        samples = []
        data_dir = os.path.dirname(flow_files[0]) if flow_files else None
        for i, flow_file in enumerate(flow_files):
            if i < len(split_labels) and split_labels[i] == target_label:
                if self._verify_sample_files(flow_file, data_dir):
                    samples.append(flow_file)
        
        return samples
    
    def _create_split(self, flow_files, val_ratio):
        """Create train/val split if no official split file exists."""
        random.seed(42)
        indices = list(range(len(flow_files)))
        random.shuffle(indices)
        
        val_size = int(len(flow_files) * val_ratio)
        
        if self.split == 'train':
            selected_indices = indices[val_size:]
        else:
            selected_indices = indices[:val_size]
        
        data_dir = os.path.dirname(flow_files[0]) if flow_files else None
        valid_samples = []
        for idx in sorted(selected_indices):
            flow_file = flow_files[idx]
            if self._verify_sample_files(flow_file, data_dir):
                valid_samples.append(flow_file)
        
        return valid_samples

    def _verify_sample_files(self, flow_file, data_dir=None):
        """Verify that all required files for a sample exist and can be opened."""
        if data_dir is None:
            data_dir = os.path.dirname(flow_file)
        
        base_name = os.path.basename(flow_file).replace('_flow.flo', '')
        img1_file = os.path.join(data_dir, f'{base_name}_img1.ppm')
        img2_file = os.path.join(data_dir, f'{base_name}_img2.ppm')
        
        if not os.path.exists(flow_file):
            return False
        if not os.path.exists(img1_file):
            return False
        if not os.path.exists(img2_file):
            return False
        
        try:
            img = Image.open(img1_file)
            img.load()
            img.close()
        except (OSError, IOError, Exception):
            return False
        
        try:
            img = Image.open(img2_file)
            img.load()
            img.close()
        except (OSError, IOError, Exception):
            return False
        
        return True
    
    def _load_flow_file(self, flow_file):
        """Load optical flow from .flo file."""
        with open(flow_file, 'rb') as f:
            header = f.read(4)
            if header != b'PIEH':
                raise ValueError(f"Invalid .flo file: {flow_file}")

            width = np.frombuffer(f.read(4), dtype=np.int32)[0]
            height = np.frombuffer(f.read(4), dtype=np.int32)[0]

            flow_data = np.frombuffer(f.read(), dtype=np.float32)
            flow = flow_data.reshape((height, width, 2))

            return flow

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        flow_file = self.samples[idx]
        base_name = os.path.basename(flow_file).replace('_flow.flo', '')
        data_dir = os.path.dirname(flow_file)

        img1_file = os.path.join(data_dir, f'{base_name}_img1.ppm')
        img2_file = os.path.join(data_dir, f'{base_name}_img2.ppm')

        if not os.path.exists(img1_file):
            raise FileNotFoundError(f"Image file not found: {img1_file}")
        if not os.path.exists(img2_file):
            raise FileNotFoundError(f"Image file not found: {img2_file}")
        if not os.path.exists(flow_file):
            raise FileNotFoundError(f"Flow file not found: {flow_file}")

        try:
            img1 = Image.open(img1_file).convert('RGB')
        except (OSError, IOError) as e:
            raise OSError(f"Corrupted or truncated image file: {img1_file}. Error: {e}")
        
        try:
            img2 = Image.open(img2_file).convert('RGB')
        except (OSError, IOError) as e:
            raise OSError(f"Corrupted or truncated image file: {img2_file}. Error: {e}")

        flow = self._load_flow_file(flow_file)
        flow = torch.from_numpy(flow.copy())  # (H, W, 2)
        
        if self.augment:
            img1, img2, flow = self._augment(img1, img2, flow)
        
        orig_h, orig_w = flow.shape[:2]
        target_h, target_w = self.image_size
        
        img1 = TF.resize(img1, self.image_size)
        img2 = TF.resize(img2, self.image_size)
        
        flow = flow.permute(2, 0, 1).unsqueeze(0)  # (1, 2, H, W)
        flow = torch.nn.functional.interpolate(
            flow, size=self.image_size, mode='bilinear', align_corners=True
        )
        flow = flow.squeeze(0)  # (2, H, W)
        
        flow[0] *= target_w / orig_w  # Scale x
        flow[1] *= target_h / orig_h  # Scale y
        
        img1 = TF.to_tensor(img1) * 2 - 1
        img2 = TF.to_tensor(img2) * 2 - 1

        sample = {
            'frame_0': img1,
            'frame_1': img2,
            'flow_gt': flow,
            'sample_id': base_name
        }

        return sample
    
    def _augment(self, img1, img2, flow):
        """Apply data augmentation to images and flow."""
        # Random horizontal flip
        if random.random() > 0.5:
            img1 = TF.hflip(img1)
            img2 = TF.hflip(img2)
            flow = torch.flip(flow, dims=[1])  
            flow[:, :, 0] *= -1  
        
        # Random vertical flip
        if random.random() > 0.5:
            img1 = TF.vflip(img1)
            img2 = TF.vflip(img2)
            flow = torch.flip(flow, dims=[0])  
            flow[:, :, 1] *= -1  
        
        if random.random() > 0.5:
            color_jitter = transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            )
            img1 = color_jitter(img1)
            img2 = color_jitter(img2)
        
        return img1, img2, flow


def create_flying_chairs_loaders(config, distributed=False, rank=0, world_size=1):
    """
    Create train/val data loaders for FlyingChairs.

    Args:
        config: Configuration object with data parameters
        distributed: Whether to use distributed sampling
        rank: Process rank for distributed training
        world_size: Total number of processes

    Returns:
        Dictionary of DataLoader objects
    """
    # Get image size from config
    if hasattr(config.data, 'image_size'):
        if isinstance(config.data.image_size, (list, tuple)):
            image_size = tuple(config.data.image_size)
        else:
            image_size = (config.data.image_size, config.data.image_size)
    else:
        image_size = (384, 512) 

    max_samples = getattr(config.data, 'max_samples', None)
    if max_samples is not None and max_samples > 0:
        train_cap = int(max_samples * 0.9)
        val_cap = max(max_samples - train_cap, 1)
    else:
        train_cap = None
        val_cap = None

    verify_files = getattr(config.data, 'verify_files', True)

    train_dataset = FlyingChairsDataset(
        root_dir=config.data.root_dir,
        split='train',
        image_size=image_size,
        augment=True,
        max_samples=train_cap,
        verify_files=verify_files
    )

    val_dataset = FlyingChairsDataset(
        root_dir=config.data.root_dir,
        split='val',
        image_size=image_size,
        augment=False,
        max_samples=val_cap,
        verify_files=verify_files
    )

    if distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=config.data.batch_size // world_size, 
            sampler=train_sampler,
            num_workers=config.data.num_workers,
            pin_memory=True,
            drop_last=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config.data.batch_size // world_size,
            sampler=val_sampler,
            num_workers=config.data.num_workers,
            pin_memory=True
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.data.batch_size,
            shuffle=True,
            num_workers=config.data.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            prefetch_factor=2
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config.data.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )

    return {
        'train': train_loader,
        'val': val_loader
    }


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = './data/flying_chairs'
    
    print(f"Testing FlyingChairs dataset from: {data_dir}")
    
    try:
        train_dataset = FlyingChairsDataset(data_dir, split='train')
        val_dataset = FlyingChairsDataset(data_dir, split='val')
        
        print(f"Train samples: {len(train_dataset)}")
        print(f"Val samples: {len(val_dataset)}")
        
        if len(train_dataset) > 0:
            sample = train_dataset[0]
            print(f"\nSample structure:")
            print(f"  Frame 0 shape: {sample['frame_0'].shape}")
            print(f"  Frame 1 shape: {sample['frame_1'].shape}")
            print(f"  Flow GT shape: {sample['flow_gt'].shape}")
            print(f"  Flow GT range: [{sample['flow_gt'].min():.2f}, {sample['flow_gt'].max():.2f}]")
            print(f"  Sample ID: {sample['sample_id']}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\nPlease ensure FlyingChairs is downloaded and extracted.")
