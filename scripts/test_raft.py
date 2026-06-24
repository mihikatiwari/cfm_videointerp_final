#!/usr/bin/env python3
"""
Quick test script to verify RAFT installation and setup.
"""
import sys
import os
import torch

# Add project to path
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_dir)

from src.utils.flow_estimator import create_flow_estimator

def main():
    print("=" * 60)
    print("RAFT Installation Test")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    print("\n1. Testing flow estimator creation...")
    try:
        estimator, est_type = create_flow_estimator(device=device, use_raft=True)
        print(f"   ✅ Estimator created: {est_type}")
        
        if est_type == "RAFT":
            print("\n2. Testing RAFT with dummy frames...")
            f0 = torch.randn(1, 3, 256, 448, device=device) * 2 - 1  # [-1, 1]
            f1 = torch.randn(1, 3, 256, 448, device=device) * 2 - 1
            
            with torch.no_grad():
                flow = estimator(f0, f1)
            
            print(f"   ✅ RAFT working!")
            print(f"   Flow shape: {flow.shape}")
            print(f"   Flow stats:")
            print(f"     Min: {flow.min().item():.2f}")
            print(f"     Max: {flow.max().item():.2f}")
            print(f"     Mean: {flow.mean().item():.2f}")
            print(f"     Std: {flow.std().item():.2f}")
            
            # Check flow magnitude
            mag = torch.sqrt(flow[:, 0]**2 + flow[:, 1]**2)
            print(f"   Flow magnitude:")
            print(f"     Mean: {mag.mean().item():.2f} pixels")
            print(f"     Max: {mag.max().item():.2f} pixels")
            
            if mag.mean().item() < 0.1:
                print("\n   ⚠️  WARNING: Flow magnitude very low - RAFT may not be working correctly!")
            else:
                print("\n   ✅ Flow magnitude looks reasonable!")
                
        else:
            print("\n   ⚠️  RAFT not available - using simple estimator")
            print("   To install RAFT:")
            print("   1. cd /scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project")
            print("   2. git clone https://github.com/princeton-vl/RAFT.git")
            print("   3. cd RAFT && pip install -e .")
            print("   4. wget https://github.com/princeton-vl/RAFT/releases/download/v1.0/raft-small.pth -P models/")
            
    except Exception as e:
        print(f"\n   ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    print("Test complete!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)



