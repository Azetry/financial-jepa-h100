#!/usr/bin/env python3
"""
GPU Validation Script for NVIDIA H100
Validates CUDA installation and PyTorch compatibility
"""

import sys
import torch
import subprocess
from typing import Dict, Any

def check_cuda() -> Dict[str, Any]:
    """Check CUDA installation"""
    result = {}
    
    try:
        # Check nvidia-smi
        output = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        result['nvidia_smi'] = output.returncode == 0
        
        # Get driver version
        if result['nvidia_smi']:
            driver_output = subprocess.run(
                ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], 
                capture_output=True, text=True
            )
            result['driver_version'] = driver_output.stdout.strip()
            
        # Check nvcc (optional)
        try:
            nvcc_output = subprocess.run(['nvcc', '--version'], capture_output=True, text=True)
            if nvcc_output.returncode == 0:
                import re
                match = re.search(r'release (\d+\.\d+)', nvcc_output.stdout)
                if match:
                    result['cuda_version'] = match.group(1)
        except FileNotFoundError:
            result['cuda_version'] = 'nvcc not found (normal for runtime-only install)'
            
    except Exception as e:
        result['error'] = str(e)
    
    return result

def check_pytorch() -> Dict[str, Any]:
    """Check PyTorch CUDA support"""
    result = {}
    
    result['pytorch_version'] = torch.__version__
    result['cuda_available'] = torch.cuda.is_available()
    result['cuda_version'] = torch.version.cuda if torch.cuda.is_available() else None
    result['cudnn_version'] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
    result['device_count'] = torch.cuda.device_count() if result['cuda_available'] else 0
    
    if result['cuda_available'] and result['device_count'] > 0:
        result['devices'] = []
        for i in range(result['device_count']):
            props = torch.cuda.get_device_properties(i)
            device_info = {
                'id': i,
                'name': torch.cuda.get_device_name(i),
                'memory_gb': props.total_memory / (1024**3),
                'compute_capability': f"{props.major}.{props.minor}",
                'multi_processor_count': props.multi_processor_count
            }
            result['devices'].append(device_info)
    
    return result

def test_gpu_operations():
    """Test basic GPU operations"""
    if not torch.cuda.is_available():
        return False
    
    try:
        device = torch.device('cuda:0')
        
        # Test computation
        x = torch.randn(1000, 1000, device=device)
        y = torch.randn(1000, 1000, device=device)
        z = torch.matmul(x, y)
        torch.cuda.synchronize()
        
        # Test mixed precision
        with torch.cuda.amp.autocast():
            z_amp = torch.matmul(x, y)
        torch.cuda.synchronize()
        
        return True
    except Exception as e:
        print(f"GPU operation failed: {e}")
        return False

def main():
    print("=" * 60)
    print("  NVIDIA H100 GPU Validation")
    print("=" * 60)
    
    # Check CUDA
    print("\n1. Checking CUDA/Driver...")
    cuda_info = check_cuda()
    print(f"   Driver: {cuda_info.get('driver_version', 'Unknown')}")
    print(f"   CUDA Toolkit: {cuda_info.get('cuda_version', 'Not installed')}")
    
    # Check PyTorch
    print("\n2. Checking PyTorch...")
    pytorch_info = check_pytorch()
    print(f"   PyTorch: {pytorch_info['pytorch_version']}")
    print(f"   CUDA Support: {pytorch_info['cuda_available']}")
    print(f"   CUDA Version: {pytorch_info['cuda_version']}")
    print(f"   cuDNN: {pytorch_info['cudnn_version']}")
    
    if pytorch_info['cuda_available']:
        print(f"\n3. Detected {pytorch_info['device_count']} GPU(s):")
        for device in pytorch_info.get('devices', []):
            print(f"   GPU {device['id']}: {device['name']}")
            print(f"      Memory: {device['memory_gb']:.1f} GB")
            print(f"      Compute: {device['compute_capability']}")
    
    # Test operations
    print("\n4. Testing GPU operations...")
    if test_gpu_operations():
        print("   ✓ GPU operations successful")
    else:
        print("   ✗ GPU operations failed")
    
    print("\n" + "=" * 60)
    if pytorch_info['cuda_available']:
        print("✓ System is ready for Financial JEPA on H100!")
    else:
        print("✗ GPU setup incomplete. Please check CUDA installation.")
    print("=" * 60)

if __name__ == "__main__":
    main()
