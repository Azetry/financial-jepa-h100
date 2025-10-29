#!/usr/bin/env python3
"""
Benchmark Script for Financial JEPA on H100
Author: Claude Code Assistant
Date: 2025-10-29
"""

import os
import sys
import torch
import time
import argparse
import numpy as np
from typing import Dict, List, Any

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.jepa_model import IJEPAFinancialAnalyzer, JEPAConfig
from src.models.pattern_detector import FinancialPatternDetector, PatternConfig
from src.inference.engine import OptimizedInferenceEngine, InferenceConfig
from src.inference.h100_optimizer import H100InferenceOptimizer, H100OptimizationConfig
from src.utils.gpu_monitor import H100Monitor


class Benchmarker:
    """Comprehensive benchmarking for H100 performance"""

    def __init__(self, gpu_ids: List[int] = None):
        self.gpu_ids = gpu_ids or [0]
        self.device = torch.device(f"cuda:{self.gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
        self.monitor = H100Monitor(self.gpu_ids)
        self.results = {}

    def benchmark_jepa_model(self, batch_sizes: List[int] = None,
                            num_iterations: int = 100) -> Dict[str, Any]:
        """Benchmark JEPA model performance"""
        if batch_sizes is None:
            batch_sizes = [1, 4, 8, 16, 32, 64]

        print("\n" + "="*60)
        print("Benchmarking I-JEPA Model")
        print("="*60)

        config = JEPAConfig(
            use_fp8=True,
            use_flash_attention=True,
            use_cuda_graphs=True
        )
        model = IJEPAFinancialAnalyzer(config).to(self.device)
        model.eval()

        results = {
            'model': 'I-JEPA',
            'parameters': sum(p.numel() for p in model.parameters()) / 1e6,
            'batch_results': {}
        }

        for batch_size in batch_sizes:
            print(f"\nBatch size: {batch_size}")

            # Create test input
            test_input = torch.randn(batch_size, 3, 224, 224).to(self.device)

            # Warmup
            print("  Warming up...")
            for _ in range(10):
                with torch.no_grad():
                    _ = model(test_input, training=False)

            # Benchmark
            torch.cuda.synchronize()
            start_time = time.perf_counter()

            for _ in range(num_iterations):
                with torch.no_grad():
                    _ = model(test_input, training=False)

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_time

            # Calculate metrics
            throughput = (batch_size * num_iterations) / elapsed
            latency = (elapsed / num_iterations) * 1000  # ms
            per_sample_latency = latency / batch_size

            # Get memory usage
            memory_allocated = torch.cuda.memory_allocated(self.device) / 1e9
            memory_reserved = torch.cuda.memory_reserved(self.device) / 1e9

            results['batch_results'][batch_size] = {
                'throughput_samples_per_sec': throughput,
                'batch_latency_ms': latency,
                'per_sample_latency_ms': per_sample_latency,
                'memory_allocated_gb': memory_allocated,
                'memory_reserved_gb': memory_reserved
            }

            print(f"  Throughput: {throughput:.2f} samples/sec")
            print(f"  Batch latency: {latency:.2f} ms")
            print(f"  Per-sample latency: {per_sample_latency:.2f} ms")
            print(f"  Memory: {memory_allocated:.2f} GB allocated, {memory_reserved:.2f} GB reserved")

        return results

    def benchmark_precision_modes(self, batch_size: int = 16,
                                 num_iterations: int = 100) -> Dict[str, Any]:
        """Compare different precision modes"""
        print("\n" + "="*60)
        print("Benchmarking Precision Modes")
        print("="*60)

        results = {}

        # Test configurations
        configs = [
            ('FP32', False, False, torch.float32),
            ('FP16', True, False, torch.float16),
            ('TF32', False, True, torch.float32),
            ('FP8', True, True, torch.float32)  # FP8 if available
        ]

        for name, use_amp, use_tf32, dtype in configs:
            print(f"\nTesting {name} precision...")

            # Set TF32 mode
            torch.backends.cuda.matmul.allow_tf32 = use_tf32
            torch.backends.cudnn.allow_tf32 = use_tf32

            # Create model
            config = JEPAConfig(use_fp8=(name == 'FP8'))
            model = IJEPAFinancialAnalyzer(config).to(self.device)
            model.eval()

            # Create test input
            test_input = torch.randn(batch_size, 3, 224, 224).to(self.device)

            # Warmup
            for _ in range(10):
                with torch.no_grad():
                    if use_amp and name != 'FP8':
                        with torch.cuda.amp.autocast(dtype=dtype):
                            _ = model(test_input, training=False)
                    else:
                        _ = model(test_input, training=False)

            # Benchmark
            torch.cuda.synchronize()
            start_time = time.perf_counter()

            for _ in range(num_iterations):
                with torch.no_grad():
                    if use_amp and name != 'FP8':
                        with torch.cuda.amp.autocast(dtype=dtype):
                            _ = model(test_input, training=False)
                    else:
                        _ = model(test_input, training=False)

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_time

            # Calculate metrics
            throughput = (batch_size * num_iterations) / elapsed
            latency = (elapsed / num_iterations) * 1000

            results[name] = {
                'throughput': throughput,
                'latency_ms': latency,
                'speedup': 1.0  # Will calculate relative to FP32
            }

            print(f"  Throughput: {throughput:.2f} samples/sec")
            print(f"  Latency: {latency:.2f} ms")

        # Calculate speedups relative to FP32
        fp32_throughput = results['FP32']['throughput']
        for name in results:
            results[name]['speedup'] = results[name]['throughput'] / fp32_throughput

        return results

    def benchmark_cuda_graphs(self, batch_size: int = 16,
                            num_iterations: int = 100) -> Dict[str, Any]:
        """Benchmark CUDA graphs performance"""
        print("\n" + "="*60)
        print("Benchmarking CUDA Graphs")
        print("="*60)

        config = JEPAConfig(use_cuda_graphs=True)
        model = IJEPAFinancialAnalyzer(config).to(self.device)
        model.eval()

        test_input = torch.randn(batch_size, 3, 224, 224).to(self.device)

        # Without CUDA graphs
        print("\nWithout CUDA graphs:")
        torch.cuda.synchronize()
        start_time = time.perf_counter()

        for _ in range(num_iterations):
            with torch.no_grad():
                _ = model(test_input, training=False)

        torch.cuda.synchronize()
        time_without = time.perf_counter() - start_time

        # With CUDA graphs
        print("With CUDA graphs:")
        model.compile_with_cuda_graph(test_input)

        torch.cuda.synchronize()
        start_time = time.perf_counter()

        for _ in range(num_iterations):
            if model.cuda_graph:
                model.static_input.copy_(test_input)
                model.cuda_graph.replay()
            else:
                with torch.no_grad():
                    _ = model(test_input, training=False)

        torch.cuda.synchronize()
        time_with = time.perf_counter() - start_time

        speedup = time_without / time_with

        results = {
            'without_graphs': {
                'total_time': time_without,
                'throughput': (batch_size * num_iterations) / time_without,
                'latency_ms': (time_without / num_iterations) * 1000
            },
            'with_graphs': {
                'total_time': time_with,
                'throughput': (batch_size * num_iterations) / time_with,
                'latency_ms': (time_with / num_iterations) * 1000
            },
            'speedup': speedup
        }

        print(f"\n  Without graphs: {results['without_graphs']['latency_ms']:.2f} ms")
        print(f"  With graphs: {results['with_graphs']['latency_ms']:.2f} ms")
        print(f"  Speedup: {speedup:.2f}x")

        return results

    def benchmark_end_to_end(self, num_samples: int = 100) -> Dict[str, Any]:
        """Benchmark complete inference pipeline"""
        print("\n" + "="*60)
        print("End-to-End Pipeline Benchmark")
        print("="*60)

        # Create inference engine
        config = InferenceConfig(
            batch_size=16,
            use_cuda_graphs=True,
            num_workers=2
        )
        engine = OptimizedInferenceEngine(config)
        engine.load_models()

        # Create test data
        test_images = [torch.randn(3, 224, 224) for _ in range(num_samples)]

        # Benchmark
        print(f"\nProcessing {num_samples} samples...")
        start_time = time.perf_counter()

        results = engine.batch_infer(test_images)

        elapsed = time.perf_counter() - start_time

        # Calculate metrics
        throughput = num_samples / elapsed
        avg_latency = (elapsed / num_samples) * 1000

        e2e_results = {
            'total_samples': num_samples,
            'total_time': elapsed,
            'throughput': throughput,
            'avg_latency_ms': avg_latency,
            'patterns_detected': sum(1 for r in results if r.get('patterns'))
        }

        print(f"  Total time: {elapsed:.2f} seconds")
        print(f"  Throughput: {throughput:.2f} samples/sec")
        print(f"  Average latency: {avg_latency:.2f} ms")
        print(f"  Patterns detected: {e2e_results['patterns_detected']}")

        return e2e_results

    def run_full_benchmark(self) -> Dict[str, Any]:
        """Run complete benchmark suite"""
        print("\n" + "="*60)
        print("Financial JEPA H100 Benchmark Suite")
        print("="*60)

        # Get GPU info
        gpu_metrics = self.monitor.get_all_gpu_metrics()
        if gpu_metrics:
            print(f"\nGPU: {gpu_metrics[0].name}")
            print(f"Memory: {gpu_metrics[0].memory_total_gb:.1f} GB")
            print(f"Current utilization: {gpu_metrics[0].gpu_utilization}%")
            print(f"Temperature: {gpu_metrics[0].temperature}°C")

        # Run benchmarks
        self.results['jepa_model'] = self.benchmark_jepa_model()
        self.results['precision_modes'] = self.benchmark_precision_modes()
        self.results['cuda_graphs'] = self.benchmark_cuda_graphs()
        self.results['end_to_end'] = self.benchmark_end_to_end()

        # Summary
        self.print_summary()

        return self.results

    def print_summary(self):
        """Print benchmark summary"""
        print("\n" + "="*60)
        print("BENCHMARK SUMMARY")
        print("="*60)

        # Best throughput
        if 'jepa_model' in self.results:
            batch_results = self.results['jepa_model']['batch_results']
            best_batch = max(batch_results.items(),
                           key=lambda x: x[1]['throughput_samples_per_sec'])
            print(f"\nBest throughput: {best_batch[1]['throughput_samples_per_sec']:.2f} samples/sec")
            print(f"  (Batch size: {best_batch[0]})")

        # Precision comparison
        if 'precision_modes' in self.results:
            print("\nPrecision speedups (vs FP32):")
            for mode, metrics in self.results['precision_modes'].items():
                print(f"  {mode}: {metrics['speedup']:.2f}x")

        # CUDA graphs speedup
        if 'cuda_graphs' in self.results:
            print(f"\nCUDA Graphs speedup: {self.results['cuda_graphs']['speedup']:.2f}x")

        # End-to-end performance
        if 'end_to_end' in self.results:
            e2e = self.results['end_to_end']
            print(f"\nEnd-to-end performance:")
            print(f"  Throughput: {e2e['throughput']:.2f} samples/sec")
            print(f"  Latency: {e2e['avg_latency_ms']:.2f} ms")

        # Performance vs target
        print("\n" + "-"*60)
        print("Performance vs H100 Targets:")
        if 'jepa_model' in self.results:
            best_throughput = max(r['throughput_samples_per_sec']
                                 for r in self.results['jepa_model']['batch_results'].values())
            best_latency = min(r['per_sample_latency_ms']
                             for r in self.results['jepa_model']['batch_results'].values())

            print(f"  Target: >200 charts/sec, Achieved: {best_throughput:.0f} ✓"
                  if best_throughput > 200 else
                  f"  Target: >200 charts/sec, Achieved: {best_throughput:.0f} ✗")
            print(f"  Target: <30ms latency, Achieved: {best_latency:.1f}ms ✓"
                  if best_latency < 30 else
                  f"  Target: <30ms latency, Achieved: {best_latency:.1f}ms ✗")


def main():
    parser = argparse.ArgumentParser(description='Benchmark Financial JEPA on H100')
    parser.add_argument('--gpu', type=str, default='0',
                       help='GPU IDs to use (comma-separated)')
    parser.add_argument('--iterations', type=int, default=100,
                       help='Number of iterations per benchmark')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file for results (JSON)')
    args = parser.parse_args()

    # Parse GPU IDs
    gpu_ids = [int(x) for x in args.gpu.split(',')]

    # Run benchmark
    benchmarker = Benchmarker(gpu_ids)
    results = benchmarker.run_full_benchmark()

    # Save results if requested
    if args.output:
        import json
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()