#!/usr/bin/env python3
"""
Quick script to verify that CFM and baseline checkpoints are different.
"""
import torch
import os
import hashlib

CHECKPOINTS_DIR = "/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/checkpoints"
CFM_CKPT = f"{CHECKPOINTS_DIR}/vimeo_interp_cfm_best.pth"
BASELINE_CKPT = f"{CHECKPOINTS_DIR}/vimeo_interp_best.pth"

print("="*60)
print("Checkpoint Verification")
print("="*60)

# Check if files exist
print(f"\nCFM checkpoint: {CFM_CKPT}")
if os.path.exists(CFM_CKPT):
    size_cfm = os.path.getsize(CFM_CKPT) / (1024*1024)
    print(f"  ✓ Exists ({size_cfm:.2f} MB)")
else:
    print(f"  ✗ NOT FOUND")
    CFM_CKPT = None

print(f"\nBaseline checkpoint: {BASELINE_CKPT}")
if os.path.exists(BASELINE_CKPT):
    size_base = os.path.getsize(BASELINE_CKPT) / (1024*1024)
    print(f"  ✓ Exists ({size_base:.2f} MB)")
else:
    print(f"  ✗ NOT FOUND")
    BASELINE_CKPT = None

if CFM_CKPT and BASELINE_CKPT:
    print("\n" + "="*60)
    print("Comparing Checkpoints")
    print("="*60)
    
    # Load both checkpoints
    cfm_state = torch.load(CFM_CKPT, map_location='cpu')
    base_state = torch.load(BASELINE_CKPT, map_location='cpu')
    
    # Get state dicts
    cfm_sd = cfm_state.get("model_state_dict", cfm_state)
    base_sd = base_state.get("model_state_dict", base_state)
    
    # Clean keys
    def clean_keys(sd):
        cleaned = {}
        for k, v in sd.items():
            new_k = k
            if new_k.startswith("module."):
                new_k = new_k[len("module."):]
            if new_k.startswith("t."):
                new_k = "flow_net." + new_k[len("t."):]
            cleaned[new_k] = v
        return cleaned
    
    cfm_clean = clean_keys(cfm_sd)
    base_clean = clean_keys(base_sd)
    
    # Compare
    print(f"\nCFM checkpoint keys: {len(cfm_clean)}")
    print(f"Baseline checkpoint keys: {len(base_clean)}")
    
    # Check if they're identical
    if cfm_clean.keys() == base_clean.keys():
        print("\n✓ Key sets match")
        
        # Compare parameter values
        identical_params = 0
        different_params = 0
        total_params = 0
        
        for key in cfm_clean.keys():
            if key in base_clean:
                total_params += 1
                cfm_val = cfm_clean[key]
                base_val = base_clean[key]
                
                if torch.equal(cfm_val, base_val):
                    identical_params += 1
                else:
                    different_params += 1
                    if different_params <= 3:  # Show first 3 differences
                        diff = (cfm_val - base_val).abs().max().item()
                        print(f"  Different: {key} (max diff: {diff:.6f})")
        
        print(f"\nParameter comparison:")
        print(f"  Identical: {identical_params}/{total_params}")
        print(f"  Different: {different_params}/{total_params}")
        
        if identical_params == total_params:
            print("\n⚠️  WARNING: Checkpoints are IDENTICAL!")
            print("   This explains why you're getting the same PSNR values.")
        else:
            similarity = identical_params / total_params * 100
            print(f"\n  Similarity: {similarity:.1f}%")
            if similarity > 90:
                print("  ⚠️  WARNING: Checkpoints are very similar (>90%)")
    else:
        print("\n✗ Key sets don't match")
        print(f"  Keys only in CFM: {set(cfm_clean.keys()) - set(base_clean.keys())}")
        print(f"  Keys only in Baseline: {set(base_clean.keys()) - set(cfm_clean.keys())}")

print("\n" + "="*60)

