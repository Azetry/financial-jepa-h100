#!/usr/bin/env python3
"""Quick test to verify setup"""

import torch
import sys

print("Testing PyTorch and CUDA setup...")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        print(f"  Memory: {props.total_memory / 1024**3:.1f} GB")
        print(f"  Compute Capability: {props.major}.{props.minor}")
    
    # Quick performance test
    print("\nRunning quick benchmark...")
    device = torch.device('cuda:0')
    
    # Warmup
    x = torch.randn(1024, 1024, device=device)
    y = torch.randn(1024, 1024, device=device)
    
    import time
    torch.cuda.synchronize()
    start = time.time()
    
    for _ in range(100):
        with torch.cuda.amp.autocast():
            z = torch.matmul(x, y)
    
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    print(f"100 matrix multiplications (1024x1024) took: {elapsed:.3f} seconds")
    print(f"Throughput: {100/elapsed:.1f} ops/sec")
    
    print("\n✅ Setup successful! Your H100 is ready.")
else:
    print("\n❌ CUDA not available. Please check your installation.")
    sys.exit(1)
