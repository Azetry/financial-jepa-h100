#!/usr/bin/env python3
"""
Simplified Benchmark Script for Financial JEPA on H100
"""

import os
import sys
import torch
import time
import json
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models.jepa_model import IJEPAFinancialAnalyzer, JEPAConfig
from src.utils.gpu_monitor import H100Monitor


def run_simple_benchmark():
    """Run simplified benchmark without CUDA graphs"""
    results = {
        "gpu_info": {},
        "model_performance": {},
        "precision_comparison": {},
        "memory_usage": {}
    }

    # GPU Information
    if torch.cuda.is_available():
        results["gpu_info"] = {
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0),
            "total_memory_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
            "compute_capability": f"{torch.cuda.get_device_properties(0).major}.{torch.cuda.get_device_properties(0).minor}"
        }

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Test with different batch sizes
    print("\nTesting different batch sizes...")
    batch_sizes = [1, 8, 16, 32, 64]

    # Create model without CUDA graphs
    config = JEPAConfig(
        use_fp8=False,  # Disabled since Transformer Engine not available
        use_flash_attention=False,  # Disabled since Flash Attention not available
        use_cuda_graphs=False,  # Disabled to avoid errors
        compile_model=False  # Disabled to avoid compilation issues
    )

    model = IJEPAFinancialAnalyzer(config).to(device)
    model.eval()

    for batch_size in batch_sizes:
        print(f"  Batch size: {batch_size}")

        # Create test input
        test_input = torch.randn(batch_size, 3, 224, 224).to(device)

        # Warmup
        for _ in range(10):
            with torch.no_grad():
                _ = model(test_input, training=False)

        # Measure
        torch.cuda.synchronize()
        start = time.perf_counter()

        num_iterations = 50
        for _ in range(num_iterations):
            with torch.no_grad():
                _ = model(test_input, training=False)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        # Calculate metrics
        throughput = (batch_size * num_iterations) / elapsed
        latency = (elapsed / num_iterations) * 1000

        # Memory usage
        mem_allocated = torch.cuda.memory_allocated(device) / 1e9
        mem_reserved = torch.cuda.memory_reserved(device) / 1e9

        results["model_performance"][f"batch_{batch_size}"] = {
            "throughput_samples_per_sec": throughput,
            "latency_ms": latency,
            "per_sample_latency_ms": latency / batch_size,
            "memory_allocated_gb": mem_allocated,
            "memory_reserved_gb": mem_reserved
        }

    # Test precision modes
    print("\nTesting precision modes...")
    batch_size = 16
    test_input = torch.randn(batch_size, 3, 224, 224).to(device)

    precisions = [
        ("FP32", False, torch.float32),
        ("FP16", True, torch.float16),
        ("TF32", False, torch.float32)  # TF32 is enabled by default on H100
    ]

    for name, use_amp, dtype in precisions:
        print(f"  {name}")

        # Set TF32 mode
        if name == "TF32":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        # Warmup
        for _ in range(10):
            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast('cuda', dtype=dtype):
                        _ = model(test_input, training=False)
                else:
                    _ = model(test_input, training=False)

        # Measure
        torch.cuda.synchronize()
        start = time.perf_counter()

        for _ in range(50):
            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast('cuda', dtype=dtype):
                        _ = model(test_input, training=False)
                else:
                    _ = model(test_input, training=False)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        throughput = (batch_size * 50) / elapsed
        latency = (elapsed / 50) * 1000

        results["precision_comparison"][name] = {
            "throughput": throughput,
            "latency_ms": latency
        }

    # Calculate speedups
    fp32_throughput = results["precision_comparison"]["FP32"]["throughput"]
    for precision in results["precision_comparison"]:
        results["precision_comparison"][precision]["speedup"] = \
            results["precision_comparison"][precision]["throughput"] / fp32_throughput

    # Summary statistics
    best_throughput = max(
        perf["throughput_samples_per_sec"]
        for perf in results["model_performance"].values()
    )
    best_latency = min(
        perf["per_sample_latency_ms"]
        for perf in results["model_performance"].values()
    )

    results["summary"] = {
        "best_throughput": best_throughput,
        "best_latency": best_latency,
        "target_throughput_achieved": best_throughput > 200,
        "target_latency_achieved": best_latency < 30
    }

    return results


if __name__ == "__main__":
    print("="*60)
    print("Financial JEPA H100 Simplified Benchmark")
    print("="*60)

    results = run_simple_benchmark()

    # Save results
    with open("simplified_benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY")
    print("="*60)

    if "gpu_info" in results:
        print(f"\nGPU: {results['gpu_info']['device_name']}")
        print(f"Memory: {results['gpu_info']['total_memory_gb']:.1f} GB")

    if "summary" in results:
        print(f"\nBest Throughput: {results['summary']['best_throughput']:.1f} samples/sec")
        print(f"Best Latency: {results['summary']['best_latency']:.2f} ms")
        print(f"Target Throughput (>200): {'✅ PASSED' if results['summary']['target_throughput_achieved'] else '❌ FAILED'}")
        print(f"Target Latency (<30ms): {'✅ PASSED' if results['summary']['target_latency_achieved'] else '❌ FAILED'}")

    print("\nPrecision Speedups (vs FP32):")
    for precision, data in results["precision_comparison"].items():
        print(f"  {precision}: {data['speedup']:.2f}x")

    print("\nResults saved to: simplified_benchmark_results.json")