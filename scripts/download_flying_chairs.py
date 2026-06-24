#!/usr/bin/env python3
"""
Download script for FlyingChairs dataset.

FlyingChairs is a synthetic optical flow dataset perfect for initial experiments.
"""

import os
import urllib.request
import tarfile
from pathlib import Path
import shutil
import argparse


def download_file(url, destination):
    """Download file with progress bar."""
    print(f"Downloading {url}...")

    with urllib.request.urlopen(url) as response:
        total_size = int(response.headers.get('Content-Length', 0))
        downloaded = 0

        with open(destination, 'wb') as f:
            while True:
                chunk = response.read(8192)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)

                if total_size > 0:
                    progress = int(50 * downloaded / total_size)
                    print(f"\r[{'='*progress}{' '*(50-progress)}] {downloaded}/{total_size} bytes", end='')

    print("\nDownload completed!")


def extract_tarfile(tar_path, extract_to):
    """Extract tar.gz file."""
    print(f"Extracting {tar_path}...")

    with tarfile.open(tar_path, 'r:gz') as tar:
        tar.extractall(extract_to)

    print("Extraction completed!")


def create_train_val_split(data_dir, train_ratio=0.8):
    """Create train/val split for FlyingChairs."""
    data_path = Path(data_dir) / 'data'

    if not data_path.exists():
        print(f"Data directory not found: {data_path}")
        return

    # Find all flow files
    flow_files = list(data_path.glob('*_flow.flo'))
    total_samples = len(flow_files)

    print(f"Found {total_samples} samples")

    # Shuffle and split
    import random
    random.seed(42)  # For reproducibility
    indices = list(range(total_samples))
    random.shuffle(indices)

    train_size = int(total_samples * train_ratio)
    train_indices = set(indices[:train_size])
    val_indices = set(indices[train_size:])

    # Create train/val directories
    train_dir = Path(data_dir) / 'train' / 'data'
    val_dir = Path(data_dir) / 'val' / 'data'

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    print("Creating train/val split...")

    for i, flow_file in enumerate(flow_files):
        # Get base name (e.g., '00001')
        base_name = flow_file.stem.replace('_flow', '')

        # Find corresponding files
        img1_file = flow_file.parent / f'{base_name}_img1.ppm'
        img2_file = flow_file.parent / f'{base_name}_img2.ppm'

        # Determine destination
        if i in train_indices:
            dest_dir = train_dir
        else:
            dest_dir = val_dir

        # Copy files
        for src_file in [flow_file, img1_file, img2_file]:
            if src_file.exists():
                shutil.copy2(src_file, dest_dir / src_file.name)

    print(f"Train set: {len(train_indices)} samples")
    print(f"Val set: {len(val_indices)} samples")


def main():
    parser = argparse.ArgumentParser(description='Download FlyingChairs Dataset')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Base data directory')
    parser.add_argument('--skip_download', action='store_true',
                       help='Skip download if files already exist')
    args = parser.parse_args()

    # URLs for FlyingChairs (try multiple sources)
    urls = [
        "https://lmb.informatik.uni-freiburg.de/data/FlyingChairs/FlyingChairs.zip",
        "https://download.visinf.tu-darmstadt.de/data/flyingchairs/FlyingChairs.zip",
        "https://github.com/princeton-vl/CornerNet/raw/master/data/flyingchairs.zip"
    ]
    filename = "FlyingChairs.zip"

    data_dir = Path(args.data_dir) / 'flying_chairs'
    data_dir.mkdir(parents=True, exist_ok=True)

    zip_path = data_dir / filename

    print("FlyingChairs Dataset Download")
    print("=" * 40)

    # Download with fallback URLs
    if not zip_path.exists() and not args.skip_download:
        success = False
        for i, url in enumerate(urls):
            try:
                print(f"Trying URL {i+1}/{len(urls)}: {url}")
                download_file(url, zip_path)
                success = True
                break
            except Exception as e:
                print(f"URL {i+1} failed: {e}")
                if zip_path.exists():
                    zip_path.unlink()  # Clean up partial download
                continue

        if not success:
            print("All download URLs failed. Please download manually from:")
            print("https://lmb.informatik.uni-freiburg.de/resources/datasets/FlyingChairs.en.html")
            return
    elif zip_path.exists():
        print(f"Dataset archive already exists: {zip_path}")

    # Extract
    if zip_path.exists():
        print("Extracting dataset...")
        # Note: FlyingChairs comes as .zip, not .tar.gz
        import zipfile
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)

        print("Extraction completed!")

        # Clean up
        zip_path.unlink()

    # Create train/val split
    create_train_val_split(data_dir)

    print("\n" + "=" * 40)
    print("FlyingChairs dataset ready!")
    print(f"Location: {data_dir}")
    print("\nTo use with OT-CFM training:")
    print("python scripts/train_ot_cfm.py --config configs/default.yaml")
    print("=" * 40)


if __name__ == '__main__':
    main()
