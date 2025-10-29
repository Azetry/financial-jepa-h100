"""
Module: H100 GPU Monitor
Purpose: Monitor NVIDIA H100 GPU metrics using nvidia-ml-py
Author: Claude Code Assistant
Date: 2025-10-29
CUDA Version: 12.0+
GPU: NVIDIA H100 80GB
"""

import time
import threading
from typing import Dict, List, Optional, Any
import warnings
from dataclasses import dataclass
import numpy as np

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False
    warnings.warn("pynvml not available. GPU monitoring disabled.")

try:
    import gpustat
    GPUSTAT_AVAILABLE = True
except ImportError:
    GPUSTAT_AVAILABLE = False


@dataclass
class GPUMetrics:
    """GPU metrics data structure"""
    gpu_id: int
    name: str
    memory_used_gb: float
    memory_total_gb: float
    memory_percent: float
    gpu_utilization: int
    temperature: int
    power_draw: float
    power_limit: float
    clock_graphics: int
    clock_memory: int
    pcie_throughput_tx: float
    pcie_throughput_rx: float
    compute_mode: str
    timestamp: float


class H100Monitor:
    """Monitor NVIDIA H100 GPU metrics"""

    def __init__(self, gpu_indices: Optional[List[int]] = None,
                 update_interval: float = 1.0):
        self.gpu_indices = gpu_indices
        self.update_interval = update_interval
        self.metrics_history = []
        self.monitoring = False
        self.monitor_thread = None

        if NVML_AVAILABLE:
            pynvml.nvmlInit()
            self.device_count = pynvml.nvmlDeviceGetCount()

            if self.gpu_indices is None:
                self.gpu_indices = list(range(self.device_count))

            self.handles = []
            for idx in self.gpu_indices:
                if idx < self.device_count:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                    self.handles.append(handle)
        else:
            self.device_count = 0
            self.handles = []

    def get_gpu_metrics(self, gpu_index: int = 0) -> Optional[GPUMetrics]:
        """Get metrics for a specific GPU"""
        if not NVML_AVAILABLE or gpu_index >= len(self.handles):
            return None

        try:
            handle = self.handles[gpu_index]

            # Basic info
            name = pynvml.nvmlDeviceGetName(handle).decode('utf-8')

            # Memory info
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            memory_used_gb = mem_info.used / 1024**3
            memory_total_gb = mem_info.total / 1024**3
            memory_percent = (mem_info.used / mem_info.total) * 100

            # Utilization
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_utilization = util.gpu

            # Temperature
            temperature = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)

            # Power
            power_draw = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # Convert to watts
            power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0

            # Clocks
            clock_graphics = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)
            clock_memory = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)

            # PCIe throughput (if available)
            try:
                pcie_tx = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_TX_BYTES) / 1024**2  # MB/s
                pcie_rx = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_RX_BYTES) / 1024**2  # MB/s
            except:
                pcie_tx = 0
                pcie_rx = 0

            # Compute mode
            compute_mode = pynvml.nvmlDeviceGetComputeMode(handle)
            compute_mode_str = {
                pynvml.NVML_COMPUTEMODE_DEFAULT: "Default",
                pynvml.NVML_COMPUTEMODE_EXCLUSIVE_THREAD: "Exclusive Thread",
                pynvml.NVML_COMPUTEMODE_PROHIBITED: "Prohibited",
                pynvml.NVML_COMPUTEMODE_EXCLUSIVE_PROCESS: "Exclusive Process"
            }.get(compute_mode, "Unknown")

            return GPUMetrics(
                gpu_id=self.gpu_indices[gpu_index],
                name=name,
                memory_used_gb=memory_used_gb,
                memory_total_gb=memory_total_gb,
                memory_percent=memory_percent,
                gpu_utilization=gpu_utilization,
                temperature=temperature,
                power_draw=power_draw,
                power_limit=power_limit,
                clock_graphics=clock_graphics,
                clock_memory=clock_memory,
                pcie_throughput_tx=pcie_tx,
                pcie_throughput_rx=pcie_rx,
                compute_mode=compute_mode_str,
                timestamp=time.time()
            )

        except Exception as e:
            warnings.warn(f"Error getting GPU metrics: {e}")
            return None

    def get_all_gpu_metrics(self) -> List[GPUMetrics]:
        """Get metrics for all monitored GPUs"""
        metrics = []
        for i in range(len(self.handles)):
            metric = self.get_gpu_metrics(i)
            if metric:
                metrics.append(metric)
        return metrics

    def start_monitoring(self):
        """Start continuous monitoring in background thread"""
        if self.monitoring:
            return

        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()

    def stop_monitoring(self):
        """Stop monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2)

    def _monitor_loop(self):
        """Background monitoring loop"""
        while self.monitoring:
            metrics = self.get_all_gpu_metrics()
            self.metrics_history.append(metrics)

            # Keep only last 1000 entries
            if len(self.metrics_history) > 1000:
                self.metrics_history = self.metrics_history[-1000:]

            time.sleep(self.update_interval)

    def get_average_metrics(self, window_seconds: float = 60) -> Dict[str, float]:
        """Get average metrics over time window"""
        if not self.metrics_history:
            return {}

        current_time = time.time()
        window_start = current_time - window_seconds

        # Filter metrics within window
        window_metrics = []
        for metrics_batch in self.metrics_history:
            for metric in metrics_batch:
                if metric.timestamp >= window_start:
                    window_metrics.append(metric)

        if not window_metrics:
            return {}

        # Calculate averages
        avg_metrics = {
            'avg_gpu_utilization': np.mean([m.gpu_utilization for m in window_metrics]),
            'avg_memory_percent': np.mean([m.memory_percent for m in window_metrics]),
            'avg_temperature': np.mean([m.temperature for m in window_metrics]),
            'avg_power_draw': np.mean([m.power_draw for m in window_metrics]),
            'max_gpu_utilization': max([m.gpu_utilization for m in window_metrics]),
            'max_memory_percent': max([m.memory_percent for m in window_metrics]),
            'max_temperature': max([m.temperature for m in window_metrics]),
            'max_power_draw': max([m.power_draw for m in window_metrics])
        }

        return avg_metrics

    def check_health(self) -> Dict[str, Any]:
        """Check GPU health status"""
        health = {
            'status': 'healthy',
            'warnings': [],
            'errors': []
        }

        metrics = self.get_all_gpu_metrics()

        for metric in metrics:
            # Temperature checks
            if metric.temperature > 85:
                health['errors'].append(f"GPU {metric.gpu_id}: Critical temperature {metric.temperature}°C")
                health['status'] = 'critical'
            elif metric.temperature > 80:
                health['warnings'].append(f"GPU {metric.gpu_id}: High temperature {metric.temperature}°C")
                if health['status'] == 'healthy':
                    health['status'] = 'warning'

            # Memory checks
            if metric.memory_percent > 95:
                health['warnings'].append(f"GPU {metric.gpu_id}: High memory usage {metric.memory_percent:.1f}%")
                if health['status'] == 'healthy':
                    health['status'] = 'warning'

            # Power checks
            if metric.power_draw > metric.power_limit * 0.95:
                health['warnings'].append(f"GPU {metric.gpu_id}: Near power limit {metric.power_draw:.1f}W/{metric.power_limit:.1f}W")

        return health

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary for H100"""
        metrics = self.get_all_gpu_metrics()

        if not metrics:
            return {'error': 'No GPU metrics available'}

        summary = {}
        for metric in metrics:
            gpu_summary = {
                'name': metric.name,
                'utilization': f"{metric.gpu_utilization}%",
                'memory': f"{metric.memory_used_gb:.1f}/{metric.memory_total_gb:.1f} GB ({metric.memory_percent:.1f}%)",
                'temperature': f"{metric.temperature}°C",
                'power': f"{metric.power_draw:.1f}/{metric.power_limit:.1f} W",
                'clocks': f"GPU: {metric.clock_graphics} MHz, Mem: {metric.clock_memory} MHz",
                'compute_mode': metric.compute_mode
            }

            # H100-specific metrics
            if 'H100' in metric.name:
                # Calculate theoretical performance
                # H100 has ~67 TFLOPS FP32, ~134 TFLOPS TF32, ~989 TFLOPS FP16
                gpu_summary['theoretical_tflops'] = {
                    'FP32': 67,
                    'TF32': 134,
                    'FP16': 989,
                    'FP8': 1979  # H100 FP8 performance
                }

                # Estimate actual performance based on utilization
                gpu_summary['estimated_tflops'] = {
                    'FP16': 989 * (metric.gpu_utilization / 100),
                    'FP8': 1979 * (metric.gpu_utilization / 100)
                }

                # Memory bandwidth (H100 has 3.35 TB/s)
                gpu_summary['memory_bandwidth'] = {
                    'theoretical': '3.35 TB/s',
                    'estimated': f"{3.35 * (metric.gpu_utilization / 100):.2f} TB/s"
                }

            summary[f'GPU_{metric.gpu_id}'] = gpu_summary

        return summary

    def __del__(self):
        """Cleanup"""
        if NVML_AVAILABLE:
            try:
                pynvml.nvmlShutdown()
            except:
                pass


def create_gpu_monitor(gpu_indices: Optional[List[int]] = None) -> H100Monitor:
    """Factory function to create GPU monitor"""
    return H100Monitor(gpu_indices)


if __name__ == "__main__":
    print("Testing H100 GPU Monitor...")

    if not NVML_AVAILABLE:
        print("pynvml not available. Install with: pip install pynvml")
    else:
        # Create monitor
        monitor = create_gpu_monitor()

        # Get current metrics
        print("\nCurrent GPU Metrics:")
        metrics = monitor.get_all_gpu_metrics()
        for metric in metrics:
            print(f"\nGPU {metric.gpu_id} ({metric.name}):")
            print(f"  Memory: {metric.memory_used_gb:.1f}/{metric.memory_total_gb:.1f} GB ({metric.memory_percent:.1f}%)")
            print(f"  Utilization: {metric.gpu_utilization}%")
            print(f"  Temperature: {metric.temperature}°C")
            print(f"  Power: {metric.power_draw:.1f}/{metric.power_limit:.1f} W")

        # Check health
        print("\nGPU Health Check:")
        health = monitor.check_health()
        print(f"  Status: {health['status']}")
        for warning in health['warnings']:
            print(f"  Warning: {warning}")
        for error in health['errors']:
            print(f"  Error: {error}")

        # Performance summary
        print("\nPerformance Summary:")
        summary = monitor.get_performance_summary()
        for gpu_id, gpu_summary in summary.items():
            if isinstance(gpu_summary, dict):
                print(f"\n{gpu_id}:")
                for key, value in gpu_summary.items():
                    print(f"  {key}: {value}")

        # Test continuous monitoring
        print("\nStarting continuous monitoring for 5 seconds...")
        monitor.start_monitoring()
        time.sleep(5)
        monitor.stop_monitoring()

        # Get average metrics
        print("\nAverage metrics over monitoring period:")
        avg_metrics = monitor.get_average_metrics(window_seconds=5)
        for key, value in avg_metrics.items():
            print(f"  {key}: {value:.2f}")

    print("\n✅ GPU monitor test completed!")