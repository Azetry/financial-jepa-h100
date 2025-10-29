"""
Module: Optimized Inference Engine
Purpose: High-performance inference engine for H100 with CUDA Graphs
Author: Claude Code Assistant
Date: 2025-10-29
CUDA Version: 12.0+
GPU: NVIDIA H100 80GB
Optimizations: CUDA Graphs, Multi-stream, Dynamic batching, TensorRT
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, List, Tuple, Any, Union
from dataclasses import dataclass
import asyncio
import threading
import queue
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
import os

# Import our modules
from src.models.jepa_model import IJEPAFinancialAnalyzer, JEPAConfig
from src.models.pattern_detector import FinancialPatternDetector, PatternConfig
from src.data.data_processor import FinancialDataProcessor, DataConfig
from src.data.chart_generator import FinancialChartGenerator, ChartConfig
from src.inference.h100_optimizer import H100InferenceOptimizer, H100OptimizationConfig


@dataclass
class InferenceConfig:
    """Configuration for inference engine"""
    # Model settings
    jepa_config: JEPAConfig = None
    pattern_config: PatternConfig = None
    h100_config: H100OptimizationConfig = None

    # Batching
    batch_size: int = 32
    max_batch_size: int = 128
    batch_timeout_ms: int = 50
    dynamic_batching: bool = True

    # Performance
    num_workers: int = 4
    use_cuda_graphs: bool = True
    use_multi_stream: bool = True
    num_streams: int = 4

    # Memory
    cache_size_mb: int = 1024
    pin_memory: bool = True
    memory_pool_size: int = 4096

    # Monitoring
    enable_monitoring: bool = True
    log_interval: int = 100
    profile_enabled: bool = False

    def __post_init__(self):
        if self.jepa_config is None:
            self.jepa_config = JEPAConfig()
        if self.pattern_config is None:
            self.pattern_config = PatternConfig()
        if self.h100_config is None:
            self.h100_config = H100OptimizationConfig()


class BatchManager:
    """Manages dynamic batching for inference"""

    def __init__(self, max_batch_size: int, timeout_ms: int):
        self.max_batch_size = max_batch_size
        self.timeout_ms = timeout_ms
        self.queue = queue.Queue()
        self.batch_ready = threading.Event()
        self.stop_flag = threading.Event()

    def add_request(self, request_id: str, data: torch.Tensor,
                   callback: callable) -> None:
        """Add a request to the batch queue"""
        self.queue.put((request_id, data, callback, time.time()))
        if self.queue.qsize() >= self.max_batch_size:
            self.batch_ready.set()

    def get_batch(self) -> Optional[List[Tuple]]:
        """Get a batch of requests"""
        batch = []
        timeout = self.timeout_ms / 1000.0
        start_time = time.time()

        while len(batch) < self.max_batch_size:
            try:
                remaining_timeout = max(0, timeout - (time.time() - start_time))
                if remaining_timeout <= 0 and batch:
                    break

                request = self.queue.get(timeout=remaining_timeout)
                batch.append(request)

                # Check if batch is full
                if len(batch) >= self.max_batch_size:
                    break

            except queue.Empty:
                if batch:
                    break
                continue

        return batch if batch else None

    def stop(self):
        """Stop the batch manager"""
        self.stop_flag.set()
        self.batch_ready.set()


class InferenceWorker(threading.Thread):
    """Worker thread for processing inference batches"""

    def __init__(self, worker_id: int, model: nn.Module,
                batch_manager: BatchManager, optimizer: H100InferenceOptimizer,
                device: torch.device):
        super().__init__()
        self.worker_id = worker_id
        self.model = model
        self.batch_manager = batch_manager
        self.optimizer = optimizer
        self.device = device
        self.stop_flag = threading.Event()

    def run(self):
        """Main worker loop"""
        while not self.stop_flag.is_set():
            batch = self.batch_manager.get_batch()
            if batch:
                self.process_batch(batch)

    def process_batch(self, batch: List[Tuple]) -> None:
        """Process a batch of requests"""
        try:
            # Unpack batch
            request_ids = [item[0] for item in batch]
            data_list = [item[1] for item in batch]
            callbacks = [item[2] for item in batch]

            # Stack data
            batch_data = torch.stack(data_list).to(self.device)

            # Run inference
            with torch.no_grad():
                outputs = self.optimizer.infer(self.model, batch_data)

            # Return results via callbacks
            for i, callback in enumerate(callbacks):
                callback(request_ids[i], outputs[i])

        except Exception as e:
            warnings.warn(f"Worker {self.worker_id} error: {e}")
            for i, callback in enumerate(callbacks):
                callback(request_ids[i], None, error=str(e))

    def stop(self):
        """Stop the worker"""
        self.stop_flag.set()


class OptimizedInferenceEngine:
    """
    High-performance inference engine for H100.

    Features:
    - Batch processing with dynamic shapes
    - FP8 inference with Transformer Engine
    - CUDA Graphs for static workloads
    - Multi-stream concurrent execution
    - TensorRT integration
    """

    def __init__(self, config: Optional[InferenceConfig] = None):
        self.config = config or InferenceConfig()

        # Initialize device
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # Initialize models
        self.jepa_model = None
        self.pattern_detector = None
        self.data_processor = None
        self.chart_generator = None

        # Initialize optimizer
        self.optimizer = H100InferenceOptimizer(self.config.h100_config)

        # Batch management
        self.batch_manager = BatchManager(
            self.config.max_batch_size,
            self.config.batch_timeout_ms
        )

        # Workers
        self.workers = []

        # Performance tracking
        self.stats = {
            'total_requests': 0,
            'total_batches': 0,
            'avg_latency_ms': 0,
            'avg_throughput': 0,
            'errors': 0
        }

        # CUDA streams
        self.streams = []
        if self.config.use_multi_stream:
            for _ in range(self.config.num_streams):
                self.streams.append(torch.cuda.Stream())

        # Memory pool
        self._init_memory_pool()

    def _init_memory_pool(self):
        """Initialize CUDA memory pool"""
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(0.9)
            if self.config.memory_pool_size > 0:
                os.environ['PYTORCH_CUDA_ALLOC_CONF'] = f'max_split_size_mb:{self.config.memory_pool_size}'

    def load_models(self):
        """Load and optimize all models"""
        print("Loading models...")

        # Load JEPA model
        self.jepa_model = IJEPAFinancialAnalyzer(self.config.jepa_config)
        self.jepa_model.eval()
        self.jepa_model = self.jepa_model.to(self.device)

        # Load pattern detector
        self.pattern_detector = FinancialPatternDetector(self.config.pattern_config)

        # Initialize data processor
        self.data_processor = FinancialDataProcessor(DataConfig())

        # Initialize chart generator
        self.chart_generator = FinancialChartGenerator(ChartConfig())

        # Optimize models
        if self.config.use_cuda_graphs:
            print("Capturing CUDA graphs...")
            sample_input = torch.randn(self.config.batch_size, 3, 224, 224).to(self.device)
            self.jepa_model = self.optimizer.optimize_model_for_inference(
                self.jepa_model,
                sample_input,
                capture_graph=True
            )

        print("Models loaded and optimized")

    def start_workers(self):
        """Start inference workers"""
        for i in range(self.config.num_workers):
            worker = InferenceWorker(
                i, self.jepa_model, self.batch_manager,
                self.optimizer, self.device
            )
            worker.start()
            self.workers.append(worker)

        print(f"Started {self.config.num_workers} inference workers")

    def stop_workers(self):
        """Stop all workers"""
        self.batch_manager.stop()
        for worker in self.workers:
            worker.stop()
        for worker in self.workers:
            worker.join()

    async def infer_async(self, image: Union[torch.Tensor, np.ndarray],
                         symbol: Optional[str] = None) -> Dict[str, Any]:
        """Asynchronous inference"""
        future = asyncio.Future()

        def callback(request_id, output, error=None):
            if error:
                future.set_exception(Exception(error))
            else:
                future.set_result(output)

        # Prepare input
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()

        if image.dim() == 3:
            image = image.unsqueeze(0)

        # Generate unique request ID
        request_id = f"{time.time()}_{np.random.randint(1000000)}"

        # Add to batch queue
        self.batch_manager.add_request(request_id, image, callback)

        # Wait for result
        result = await future

        return self._process_output(result, symbol)

    def infer(self, image: Union[torch.Tensor, np.ndarray],
             symbol: Optional[str] = None) -> Dict[str, Any]:
        """Synchronous inference"""
        # Prepare input
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()

        if image.dim() == 3:
            image = image.unsqueeze(0)

        image = image.to(self.device)

        # Direct inference (bypass batching)
        with torch.no_grad():
            outputs = self.jepa_model(image, training=False)

        return self._process_output(outputs, symbol)

    def batch_infer(self, images: List[Union[torch.Tensor, np.ndarray]],
                   symbols: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Batch inference"""
        # Prepare inputs
        batch = []
        for img in images:
            if isinstance(img, np.ndarray):
                img = torch.from_numpy(img).float()
            if img.dim() == 3:
                img = img.unsqueeze(0)
            batch.append(img)

        batch_tensor = torch.cat(batch, dim=0).to(self.device)

        # Use multi-stream if available
        if self.config.use_multi_stream and self.streams:
            results = self._multi_stream_inference(batch_tensor)
        else:
            with torch.no_grad():
                outputs = self.jepa_model(batch_tensor, training=False)
                results = outputs

        # Process outputs
        processed_results = []
        for i in range(len(images)):
            output = {k: v[i] if v.dim() > 1 else v for k, v in results.items()}
            symbol = symbols[i] if symbols else None
            processed_results.append(self._process_output(output, symbol))

        return processed_results

    def _multi_stream_inference(self, batch: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Execute inference on multiple CUDA streams"""
        batch_size = batch.shape[0]
        stream_batch_size = batch_size // len(self.streams)

        outputs = []

        for i, stream in enumerate(self.streams):
            start_idx = i * stream_batch_size
            end_idx = start_idx + stream_batch_size if i < len(self.streams) - 1 else batch_size

            stream_batch = batch[start_idx:end_idx]

            with torch.cuda.stream(stream):
                with torch.no_grad():
                    stream_output = self.jepa_model(stream_batch, training=False)
                    outputs.append(stream_output)

        # Synchronize streams
        for stream in self.streams:
            stream.synchronize()

        # Combine outputs
        combined = {}
        for key in outputs[0].keys():
            combined[key] = torch.cat([out[key] for out in outputs], dim=0)

        return combined

    def _process_output(self, raw_output: Dict[str, torch.Tensor],
                       symbol: Optional[str] = None) -> Dict[str, Any]:
        """Process model output and detect patterns"""
        result = {
            'symbol': symbol,
            'timestamp': time.time(),
            'patterns': {},
            'anomaly_score': 0.0,
            'confidence': 0.0
        }

        # Extract features
        if 'features' in raw_output:
            features = raw_output['features']

            # Detect patterns
            if self.pattern_detector:
                pattern_results = self.pattern_detector.detect(features['features'])
                result['patterns'] = pattern_results['combined_patterns']
                result['confidence'] = max(pattern_results['confidence_scores'].values(),
                                          default=0.0) if pattern_results['confidence_scores'] else 0.0

        # Get pattern predictions
        if 'patterns' in raw_output:
            raw_patterns = raw_output['patterns'].cpu().numpy()
            result['raw_patterns'] = raw_patterns.tolist()

        # Update stats
        self.stats['total_requests'] += 1

        return result

    def analyze_symbol(self, symbol: str,
                      timeframes: List[str] = None) -> Dict[str, Any]:
        """Complete analysis for a symbol"""
        if timeframes is None:
            timeframes = ['1d', '1w', '1m']

        results = {
            'symbol': symbol,
            'timeframes': {},
            'aggregated_patterns': {},
            'recommendations': []
        }

        # Fetch and process data for each timeframe
        for timeframe in timeframes:
            # Fetch data
            df = self.data_processor.fetch_data(symbol, interval=timeframe)

            if df is not None:
                # Calculate indicators
                df = self.data_processor.calculate_indicators(df)

                # Generate chart
                chart = self.chart_generator.generate(df)

                # Preprocess
                if isinstance(chart, np.ndarray):
                    chart_tensor = self.data_processor.preprocess_image(chart)
                else:
                    chart_tensor = chart

                # Run inference
                result = self.infer(chart_tensor, symbol)

                results['timeframes'][timeframe] = result

        # Aggregate patterns across timeframes
        pattern_counts = {}
        for tf_results in results['timeframes'].values():
            for pattern, confidence in tf_results.get('patterns', {}).items():
                if pattern not in pattern_counts:
                    pattern_counts[pattern] = []
                pattern_counts[pattern].append(confidence)

        for pattern, confidences in pattern_counts.items():
            avg_confidence = np.mean(confidences)
            if avg_confidence > 0.6:  # Threshold
                results['aggregated_patterns'][pattern] = float(avg_confidence)

        # Generate recommendations
        results['recommendations'] = self._generate_recommendations(results['aggregated_patterns'])

        return results

    def _generate_recommendations(self, patterns: Dict[str, float]) -> List[str]:
        """Generate trading recommendations based on detected patterns"""
        recommendations = []

        # Bullish patterns
        bullish_patterns = ['Double Bottom', 'Inverse Head and Shoulders',
                           'Ascending Triangle', 'Bullish Engulfing', 'Morning Star']
        # Bearish patterns
        bearish_patterns = ['Double Top', 'Head and Shoulders',
                           'Descending Triangle', 'Bearish Engulfing', 'Evening Star']

        bullish_score = sum(patterns.get(p, 0) for p in bullish_patterns)
        bearish_score = sum(patterns.get(p, 0) for p in bearish_patterns)

        if bullish_score > bearish_score and bullish_score > 1.0:
            recommendations.append("BULLISH: Consider long positions")
        elif bearish_score > bullish_score and bearish_score > 1.0:
            recommendations.append("BEARISH: Consider short positions or exit longs")
        else:
            recommendations.append("NEUTRAL: No clear directional bias")

        # Add pattern-specific recommendations
        for pattern, confidence in sorted(patterns.items(), key=lambda x: x[1], reverse=True)[:3]:
            if confidence > 0.7:
                recommendations.append(f"{pattern} detected with {confidence:.1%} confidence")

        return recommendations

    def benchmark(self, num_iterations: int = 100) -> Dict[str, float]:
        """Benchmark inference performance"""
        print(f"Running benchmark with {num_iterations} iterations...")

        # Create test data
        test_batch_sizes = [1, 8, 16, 32, 64]
        results = {}

        for batch_size in test_batch_sizes:
            test_input = torch.randn(batch_size, 3, 224, 224).to(self.device)

            # Warmup
            for _ in range(10):
                with torch.no_grad():
                    _ = self.jepa_model(test_input, training=False)

            # Benchmark
            torch.cuda.synchronize()
            start_time = time.perf_counter()

            for _ in range(num_iterations):
                with torch.no_grad():
                    _ = self.jepa_model(test_input, training=False)

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_time

            # Calculate metrics
            throughput = (batch_size * num_iterations) / elapsed
            latency = (elapsed / num_iterations) * 1000  # ms

            results[f'batch_{batch_size}'] = {
                'throughput_samples_per_sec': throughput,
                'latency_ms': latency,
                'batch_latency_ms': latency,
                'per_sample_latency_ms': latency / batch_size
            }

        return results

    def get_stats(self) -> Dict[str, Any]:
        """Get inference engine statistics"""
        return {
            **self.stats,
            'model_info': self.jepa_model.get_model_info() if self.jepa_model else {},
            'optimizer_info': self.optimizer.get_optimization_summary(),
            'workers': len(self.workers),
            'streams': len(self.streams)
        }


def create_inference_engine(config: Optional[InferenceConfig] = None) -> OptimizedInferenceEngine:
    """Factory function to create inference engine"""
    engine = OptimizedInferenceEngine(config)
    engine.load_models()
    engine.start_workers()
    return engine


if __name__ == "__main__":
    print("Testing Optimized Inference Engine...")

    # Create engine
    config = InferenceConfig(
        batch_size=16,
        use_cuda_graphs=True,
        num_workers=2
    )
    engine = create_inference_engine(config)

    # Test single inference
    print("\nTesting single inference...")
    test_image = torch.randn(3, 224, 224)
    result = engine.infer(test_image, symbol="TEST")
    print(f"Result keys: {result.keys()}")

    # Test batch inference
    print("\nTesting batch inference...")
    test_batch = [torch.randn(3, 224, 224) for _ in range(4)]
    results = engine.batch_infer(test_batch, symbols=["TEST1", "TEST2", "TEST3", "TEST4"])
    print(f"Processed {len(results)} samples")

    # Run benchmark
    print("\nRunning benchmark...")
    benchmark_results = engine.benchmark(num_iterations=50)
    for batch_size, metrics in benchmark_results.items():
        print(f"\n{batch_size}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.3f}")

    # Get stats
    print("\nEngine statistics:")
    stats = engine.get_stats()
    print(f"  Total requests: {stats['total_requests']}")
    print(f"  Workers: {stats['workers']}")
    print(f"  Streams: {stats['streams']}")

    # Cleanup
    engine.stop_workers()

    print("\n✅ Inference engine test completed successfully!")