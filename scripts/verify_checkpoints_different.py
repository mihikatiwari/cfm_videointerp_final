#!/usr/bin/env python3
"""
Quick script to verify that two checkpoints are actually different.
"""
import sys
import torch
import hashlib

def get_checkpoint_hash(checkpoint_path):
    """Compute a hash of the checkpoint to verify it's different."""
    state = torch.load(checkpoint_path, map_location='cpu')
    sd = state.get("model_state_dict", state)
    
    # Get first few parameter values to create a signature
    param_signature = []
    count = 0
    for k, v in sorted(sd.items()):
        if count < 5:  # First 5 parameters
            param_signature.append(f"{k}:{v.sum().item():.6f}")
            count += 1
        if count >= 5:
            break
    
    signature_str = "|".join(param_signature)
    return hashlib.md5(signature_str.encode()).hexdigest()[:16]

def compare_checkpoints(ckpt1, ckpt2):
    """Compare two checkpoints and report if they're the same."""
    print(f"Comparing checkpoints:")
    print(f"  1: {ckpt1}")
    print(f"  2: {ckpt2}")
    print()
    
    # Load both checkpoints
    state1 = torch.load(ckpt1, map_location='cpu')
    state2 = torch.load(ckpt2, map_location='cpu')
    
    sd1 = state1.get("model_state_dict", state1)
    sd2 = state2.get("model_state_dict", state2)
    
    # Compare keys
    keys1 = set(sd1.keys())
    keys2 = set(sd2.keys())
    
    print(f"Keys in checkpoint 1: {len(keys1)}")
    print(f"Keys in checkpoint 2: {len(keys2)}")
    print(f"Common keys: {len(keys1 & keys2)}")
    print(f"Only in 1: {len(keys1 - keys2)}")
    print(f"Only in 2: {len(keys2 - keys1)}")
    print()
    
    # Compare parameter values
    common_keys = keys1 & keys2
    identical_params = 0
    different_params = 0
    
    for key in sorted(common_keys)[:10]:  # Check first 10 common keys
        param1 = sd1[key]
        param2 = sd2[key]
        
        if torch.equal(param1, param2):
            identical_params += 1
            print(f"  {key}: IDENTICAL")
        else:
            different_params += 1
            diff = (param1 - param2).abs().max().item()
            print(f"  {key}: DIFFERENT (max diff: {diff:.6f})")
    
    print()
    print(f"First 10 parameters: {identical_params} identical, {different_params} different")
    
    # Compute hashes
    hash1 = get_checkpoint_hash(ckpt1)
    hash2 = get_checkpoint_hash(ckpt2)
    
    print()
    print(f"Checkpoint 1 signature: {hash1}")
    print(f"Checkpoint 2 signature: {hash2}")
    
    if hash1 == hash2:
        print()
        print("⚠️  WARNING: Checkpoints appear to be IDENTICAL!")
        return False
    else:
        print()
        print("✓ Checkpoints are DIFFERENT")
        return True

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python verify_checkpoints_different.py <checkpoint1> <checkpoint2>")
        sys.exit(1)
    
    ckpt1 = sys.argv[1]
    ckpt2 = sys.argv[2]
    
    compare_checkpoints(ckpt1, ckpt2)

