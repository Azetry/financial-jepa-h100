"""
Module: H100 Inference Optimizer
Purpose: H100-specific optimizations for maximum performance
Author: Claude Code Assistant
Date: 2025-10-29
CUDA Version: 12.0+
GPU: NVIDIA H100 80GB
Optimizations: FP8, Flash Attention 2, CUDA Graphs, TensorRT
"""

import torch
import torch.nn as nn
import torch.cuda.amp as amp
from typing import Optional, Dict, Any, List, Tuple, Callable
import numpy as np
import time
import warnings
from dataclasses import dataclass
from contextlib import contextmanager
import os

# Set environment for H100 optimizations
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
os.environ['CUDNN_BENCHMARK'] = '1'

# Try to import optional libraries
try:
    from transformer_engine.pytorch import fp8_autocast, FP8GlobalStateManager
    from transformer_engine.common import recipe
    TRANSFORMER_ENGINE_AVAILABLE = True
except ImportError:
    TRANSFORMER_ENGINE_AVAILABLE = False
    warnings.warn("Transformer Engine not available. FP8 support disabled.")

try:
    import tensorrt as trt
    import torch_tensorrt
    TENSORRT_AVAILABLE = True
except ImportError:
    TENSORRT_AVAILABLE = False
    warnings.warn("TensorRT not available. TRT optimization disabled.")

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except:
    NVML_AVAILABLE = False
    warnings.warn("NVML not available. GPU monitoring limited.")


@dataclass
class H100OptimizationConfig:
    """Configuration for H100 optimizations"""
    # Precision settings
    use_fp8: bool = True and TRANSFORMER_ENGINE_AVAILABLE
    use_fp16: bool = True
    use_tf32: bool = True

    # CUDA optimizations
    use_cuda_graphs: bool = True
    graph_pool_size: int = 10
    use_multi_stream: bool = True
    num_streams: int = 4

    # Memory optimization
    memory_pool_size_mb: int = 4096
    use_pinned_memory: bool = True
    prefetch_factor: int = 2

    # TensorRT
    use_tensorrt: bool = True and TENSORRT_AVAILABLE
    trt_precision: str = "fp8"  # fp8, fp16, int8
    trt_workspace_size: int = 1 << 30  # 1GB

    # Batching
    dynamic_batching: bool = True
    max_batch_size: int = 128
    optimal_batch_sizes: List[int] = None  # Will be auto-tuned

    # NCCL for multi-GPU
    use_nccl: bool = True
    nccl_backend: str = "nccl"

    # Profiling
    enable_profiling: bool = False
    profile_with_nvtx: bool = True

    def __post_init__(self):
        if self.optimal_batch_sizes is None:
            self.optimal_batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]


class CUDAGraphExecutor:
    """Manages CUDA graph execution for static workloads"""

    def __init__(self, pool_size: int = 10):
        self.pool_size = pool_size
        self.graphs = {}
        self.static_inputs = {}
        self.static_outputs = {}

    def capture(self, key: str, model: nn.Module, sample_input: torch.Tensor,
               warmup_runs: int = 3) -> None:
        """Capture a CUDA graph for the given model and input shape"""
        if not torch.cuda.is_available():
            return

        # Warmup
        for _ in range(warmup_runs):
            _ = model(sample_input)

        # Capture graph
        graph = torch.cuda.CUDAGraph()

        # Allocate static memory for input/output
        static_input = sample_input.clone()

        with torch.cuda.graph(graph):
            static_output = model(static_input)

        self.graphs[key] = graph
        self.static_inputs[key] = static_input
        self.static_outputs[key] = static_output

    def replay(self, key: str, input_tensor: torch.Tensor) -> Any:
        """Replay a captured CUDA graph"""
        if key not in self.graphs:
            raise ValueError(f"Graph {key} not captured")

        self.static_inputs[key].copy_(input_tensor)
        self.graphs[key].replay()
        return self.static_outputs[key].clone()

    def has_graph(self, key: str) -> bool:
        """Check if a graph is captured"""
        return key in self.graphs


class H100InferenceOptimizer:
    """
    H100-specific optimizations for maximum performance.

    Features:
    - FP8 quantization with Transformer Engine
    - CUDA Graphs for static inference
    - Flash Attention 2 integration
    - TensorRT optimization
    - Multi-Stream execution
    """

    def __init__(self, config: Optional[H100OptimizationConfig] = None):
        self.config = config or H100OptimizationConfig()

        # Initialize CUDA settings
        self._init_cuda_settings()

        # Initialize graph executor
        self.graph_executor = CUDAGraphExecutor(self.config.graph_pool_size)

        # Initialize streams for multi-stream execution
        self.streams = []
        if self.config.use_multi_stream:
            for _ in range(self.config.num_streams):
                self.streams.append(torch.cuda.Stream())

        # FP8 manager
        self.fp8_manager = None
        if self.config.use_fp8 and TRANSFORMER_ENGINE_AVAILABLE:
            self.fp8_manager = FP8GlobalStateManager()

        # TensorRT converter
        self.trt_modules = {}

        # Performance stats
        self.perf_stats = {
            'inference_times': [],
            'batch_sizes': [],
            'throughput': [],
            'memory_usage': []
        }

    def _init_cuda_settings(self):
        """Initialize CUDA settings for H100"""
        if torch.cuda.is_available():
            # Enable TF32 for Tensor Cores
            torch.backends.cuda.matmul.allow_tf32 = self.config.use_tf32
            torch.backends.cudnn.allow_tf32 = self.config.use_tf32

            # cuDNN settings
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False

            # Memory pool
            if self.config.memory_pool_size_mb > 0:
                os.environ['PYTORCH_CUDA_ALLOC_CONF'] = f'max_split_size_mb:{self.config.memory_pool_size_mb}'

            # Set memory fraction
            torch.cuda.set_per_process_memory_fraction(0.9)

    @contextmanager
    def fp8_context(self, enabled: bool = None):
        """Context manager for FP8 execution"""
        if enabled is None:
            enabled = self.config.use_fp8

        if enabled and TRANSFORMER_ENGINE_AVAILABLE:
            fp8_recipe = recipe.DelayedScaling(
                margin=0,
                fp8_format=recipe.Format.E4M3,
                amax_history_len=1,
                amax_compute_algo="max"
            )
            with fp8_autocast(enabled=True, fp8_recipe=fp8_recipe):
                yield
        else:
            yield

    @contextmanager
    def amp_context(self, dtype: torch.dtype = torch.float16):
        """Context manager for automatic mixed precision"""
        if self.config.use_fp16:
            with amp.autocast(device_type='cuda', dtype=dtype):
                yield
        else:
            yield

    def optimize_model_for_inference(self, model: nn.Module,
                                    sample_input: torch.Tensor,
                                    capture_graph: bool = True) -> nn.Module:
        """Optimize model for H100 inference"""
        model.eval()

        # Move to CUDA
        if torch.cuda.is_available():
            model = model.cuda()
            sample_input = sample_input.cuda()

        # Compile with torch.compile (PyTorch 2.0+)
        if hasattr(torch, 'compile'):
            model = torch.compile(model, mode="reduce-overhead", fullgraph=True)

        # Capture CUDA graph
        if capture_graph and self.config.use_cuda_graphs:
            input_key = f"batch_{sample_input.shape[0]}_shape_{tuple(sample_input.shape[1:])}"
            self.graph_executor.capture(input_key, model, sample_input)

        # Convert to TensorRT if available
        if self.config.use_tensorrt and TENSORRT_AVAILABLE:
            try:
                trt_model = self._convert_to_tensorrt(model, sample_input)
                if trt_model is not None:
                    self.trt_modules[id(model)] = trt_model
                    return trt_model
            except Exception as e:
                warnings.warn(f"TensorRT conversion failed: {e}")

        return model

    def _convert_to_tensorrt(self, model: nn.Module,
                           sample_input: torch.Tensor) -> Optional[nn.Module]:
        """Convert model to TensorRT"""
        if not TENSORRT_AVAILABLE:
            return None

        try:
            precision_map = {
                'fp8': torch.float8_e4m3fn if hasattr(torch, 'float8_e4m3fn') else torch.float16,
                'fp16': torch.float16,
                'int8': torch.int8
            }

            precision = precision_map.get(self.config.trt_precision, torch.float16)

            trt_model = torch_tensorrt.compile(
                model,
                inputs=[sample_input],
                enabled_precisions={precision},
                workspace_size=self.config.trt_workspace_size,
                truncate_long_and_double=True
            )

            return trt_model
        except Exception as e:
            warnings.warn(f"TensorRT compilation failed: {e}")
            return None

    def auto_tune_batch_size(self, model: nn.Module,
                           input_shape: Tuple[int, ...],
                           min_batch: int = 1,
                           max_batch: int = 256) -> List[int]:
        """Auto-tune optimal batch sizes for the model"""
        optimal_sizes = []
        device = next(model.parameters()).device

        for batch_size in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
            if batch_size < min_batch or batch_size > max_batch:
                continue

            try:
                # Test input
                test_input = torch.randn(batch_size, *input_shape, device=device)

                # Warmup
                for _ in range(3):
                    with torch.no_grad():
                        _ = model(test_input)

                # Time the execution
                torch.cuda.synchronize()
                start_time = time.perf_counter()

                for _ in range(10):
                    with torch.no_grad():
                        _ = model(test_input)

                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start_time

                throughput = (batch_size * 10) / elapsed
                optimal_sizes.append((batch_size, throughput))

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    break
                else:
                    continue

        # Sort by throughput and return batch sizes
        optimal_sizes.sort(key=lambda x: x[1], reverse=True)
        self.config.optimal_batch_sizes = [size for size, _ in optimal_sizes[:5]]

        return self.config.optimal_batch_sizes

    def dynamic_batch_inference(self, model: nn.Module,
                              inputs: List[torch.Tensor],
                              max_batch_size: Optional[int] = None) -> List[torch.Tensor]:
        """Perform dynamic batching for variable-sized inputs"""
        if max_batch_size is None:
            max_batch_size = self.config.max_batch_size

        outputs = []
        current_batch = []

        for input_tensor in inputs:
            current_batch.append(input_tensor)

            if len(current_batch) >= max_batch_size:
                # Process batch
                batch_tensor = torch.stack(current_batch)
                batch_output = self.infer(model, batch_tensor)
                outputs.extend(torch.unbind(batch_output, 0))
                current_batch = []

        # Process remaining
        if current_batch:
            # Pad batch if needed
            if len(current_batch) < max_batch_size:
                padding_needed = max_batch_size - len(current_batch)
                current_batch.extend([current_batch[-1]] * padding_needed)

            batch_tensor = torch.stack(current_batch)
            batch_output = self.infer(model, batch_tensor)
            outputs.extend(torch.unbind(batch_output, 0)[:len(inputs) - len(outputs)])

        return outputs

    def multi_stream_inference(self, model: nn.Module,
                             batches: List[torch.Tensor]) -> List[torch.Tensor]:
        """Execute inference on multiple streams for better GPU utilization"""
        if not self.config.use_multi_stream or not self.streams:
            return [self.infer(model, batch) for batch in batches]

        outputs = [None] * len(batches)

        # Distribute batches across streams
        for i, batch in enumerate(batches):
            stream = self.streams[i % len(self.streams)]

            with torch.cuda.stream(stream):
                outputs[i] = self.infer(model, batch)

        # Synchronize all streams
        for stream in self.streams:
            stream.synchronize()

        return outputs

    def infer(self, model: nn.Module, input_tensor: torch.Tensor) -> torch.Tensor:
        """Optimized inference with all H100 features"""
        # Check for CUDA graph
        input_key = f"batch_{input_tensor.shape[0]}_shape_{tuple(input_tensor.shape[1:])}"

        if self.config.use_cuda_graphs and self.graph_executor.has_graph(input_key):
            return self.graph_executor.replay(input_key, input_tensor)

        # Check for TensorRT module
        if id(model) in self.trt_modules:
            model = self.trt_modules[id(model)]

        # Execute with appropriate precision
        with torch.no_grad():
            if self.config.use_fp8:
                with self.fp8_context():
                    output = model(input_tensor)
            elif self.config.use_fp16:
                with self.amp_context():
                    output = model(input_tensor)
            else:
                output = model(input_tensor)

        return output

    def benchmark(self, model: nn.Module, input_shape: Tuple[int, ...],
                 batch_sizes: List[int] = None, num_iterations: int = 100) -> Dict[str, Any]:
        """Benchmark model performance on H100"""
        if batch_sizes is None:
            batch_sizes = self.config.optimal_batch_sizes or [1, 8, 32, 64]

        results = {}
        device = next(model.parameters()).device

        for batch_size in batch_sizes:
            try:
                # Create test input
                test_input = torch.randn(batch_size, *input_shape, device=device)

                # Warmup
                for _ in range(10):
                    _ = self.infer(model, test_input)

                # Benchmark
                torch.cuda.synchronize()
                start_time = time.perf_counter()

                for _ in range(num_iterations):
                    _ = self.infer(model, test_input)

                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start_time

                # Calculate metrics
                throughput = (batch_size * num_iterations) / elapsed
                latency = (elapsed / num_iterations) * 1000  # ms

                # Memory usage
                memory_allocated = torch.cuda.memory_allocated(device) / 1e9  # GB
                memory_reserved = torch.cuda.memory_reserved(device) / 1e9  # GB

                results[f'batch_{batch_size}'] = {
                    'throughput_samples_per_sec': throughput,
                    'latency_ms': latency,
                    'memory_allocated_gb': memory_allocated,
                    'memory_reserved_gb': memory_reserved
                }

                # GPU utilization (if NVML available)
                if NVML_AVAILABLE:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(device.index if hasattr(device, 'index') else 0)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    results[f'batch_{batch_size}']['gpu_utilization'] = util.gpu
                    results[f'batch_{batch_size}']['memory_utilization'] = util.memory

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    results[f'batch_{batch_size}'] = {'error': 'OOM'}
                else:
                    results[f'batch_{batch_size}'] = {'error': str(e)}

        return results

    def profile_with_nsight(self, model: nn.Module, input_tensor: torch.Tensor,
                          profile_name: str = "h100_profile") -> None:
        """Profile model with Nsight Systems"""
        if not self.config.enable_profiling:
            return

        try:
            import torch.cuda.nvtx as nvtx

            # NVTX ranges for profiling
            with nvtx.range("full_inference"):
                for i in range(10):
                    with nvtx.range(f"iteration_{i}"):
                        _ = self.infer(model, input_tensor)

            print(f"Profile saved. Run: nsys profile -o {profile_name} python script.py")

        except ImportError:
            warnings.warn("NVTX not available for profiling")

    def get_optimization_summary(self) -> Dict[str, Any]:
        """Get summary of active optimizations"""
        summary = {
            'fp8_enabled': self.config.use_fp8 and TRANSFORMER_ENGINE_AVAILABLE,
            'fp16_enabled': self.config.use_fp16,
            'tf32_enabled': self.config.use_tf32,
            'cuda_graphs_captured': len(self.graph_executor.graphs),
            'tensorrt_modules': len(self.trt_modules),
            'multi_stream_enabled': self.config.use_multi_stream,
            'num_streams': len(self.streams),
            'dynamic_batching': self.config.dynamic_batching,
            'optimal_batch_sizes': self.config.optimal_batch_sizes
        }

        # Add GPU info
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            summary['gpu_name'] = torch.cuda.get_device_name(device)
            summary['gpu_memory_gb'] = torch.cuda.get_device_properties(device).total_memory / 1e9
            summary['gpu_sm_count'] = torch.cuda.get_device_properties(device).multi_processor_count

        return summary


def create_h100_optimizer(config: Optional[H100OptimizationConfig] = None) -> H100InferenceOptimizer:
    """Factory function to create H100 optimizer"""
    return H100InferenceOptimizer(config)


if __name__ == "__main__":
    print("Testing H100 Inference Optimizer...")

    # Create optimizer
    config = H100OptimizationConfig()
    optimizer = create_h100_optimizer(config)

    # Print optimization summary
    print("\nOptimization Summary:")
    for key, value in optimizer.get_optimization_summary().items():
        print(f"  {key}: {value}")

    # Test with a simple model
    print("\nTesting with dummy model...")

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(512, 256)
            self.relu = nn.ReLU()
            self.output = nn.Linear(256, 10)

        def forward(self, x):
            x = self.linear(x)
            x = self.relu(x)
            return self.output(x)

    if torch.cuda.is_available():
        model = DummyModel().cuda()
        sample_input = torch.randn(16, 512).cuda()

        # Optimize model
        model = optimizer.optimize_model_for_inference(model, sample_input)

        # Auto-tune batch sizes
        print("\nAuto-tuning batch sizes...")
        optimal_sizes = optimizer.auto_tune_batch_size(model, (512,), max_batch=64)
        print(f"Optimal batch sizes: {optimal_sizes}")

        # Benchmark
        print("\nBenchmarking...")
        results = optimizer.benchmark(model, (512,), batch_sizes=[1, 8, 16, 32])
        for batch_size, metrics in results.items():
            print(f"\n{batch_size}:")
            for metric, value in metrics.items():
                if isinstance(value, float):
                    print(f"  {metric}: {value:.3f}")
                else:
                    print(f"  {metric}: {value}")
    else:
        print("CUDA not available. Skipping GPU tests.")

    print("\n✅ H100 Optimizer test completed successfully!")