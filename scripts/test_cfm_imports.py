#!/usr/bin/env python3
"""
Quick test script to verify all imports work correctly.
Run this before submitting the SLURM job to catch import errors.
"""
import sys

print("Testing imports...")

try:
    import torch
    print("✓ torch")
except ImportError as e:
    print(f"✗ torch: {e}")
    sys.exit(1)

try:
    import yaml
    print("✓ yaml")
except ImportError as e:
    print(f"✗ yaml: {e}")
    sys.exit(1)

try:
    from src.data.vimeo90k_triplet import Vimeo90KTriplet
    print("✓ src.data.vimeo90k_triplet")
except ImportError as e:
    print(f"✗ src.data.vimeo90k_triplet: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    from src.models.flow_matching import OpticalFlowCFM
    print("✓ src.models.flow_matching")
except ImportError as e:
    print(f"✗ src.models.flow_matching: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    from src.utils.flow_estimator import create_flow_estimator
    print("✓ src.utils.flow_estimator")
except ImportError as e:
    print(f"✗ src.utils.flow_estimator: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nAll imports successful!")




