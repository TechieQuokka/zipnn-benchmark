"""GPU-accelerated compression benchmarking utilities."""

import time
import gzip
import lzma
import bz2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import torch

try:
    import zipnn
    ZIPNN_AVAILABLE = True
except ImportError:
    ZIPNN_AVAILABLE = False
    print("Warning: zipnn not installed. Install with: pip install zipnn")


class GPUCompressionBenchmark:
    """Benchmark compression performance with GPU acceleration."""

    def __init__(self, device: str = 'cuda'):
        """
        Initialize GPU compression benchmark.

        Args:
            device: Device to use ('cuda' or 'cpu')
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        if device == 'cuda' and not torch.cuda.is_available():
            print(f"Warning: CUDA not available, falling back to CPU")

        self.results = []
        self.compressors = self._get_available_compressors()

        # Initialize ZipNN compressor
        if ZIPNN_AVAILABLE:
            self.zipnn_compressor = zipnn.ZipNN()
        else:
            self.zipnn_compressor = None

        if self.device == 'cuda':
            print(f"✓ GPU initialized: {torch.cuda.get_device_name(0)}")
            print(f"✓ CUDA version: {torch.version.cuda}")
            print(f"✓ GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    def _get_available_compressors(self) -> Dict[str, callable]:
        """Get dictionary of available compression methods."""
        compressors = {
            'gzip_cpu': self._compress_gzip_cpu,
            'lzma_cpu': self._compress_lzma_cpu,
            'bz2_cpu': self._compress_bz2_cpu,
        }

        if ZIPNN_AVAILABLE:
            compressors['zipnn_cpu'] = self._compress_zipnn_cpu
            if self.device == 'cuda':
                compressors['zipnn_gpu'] = self._compress_zipnn_gpu

        return compressors

    def _compress_gzip_cpu(self, data: torch.Tensor) -> bytes:
        """Compress using gzip on CPU."""
        if data.is_cuda:
            data = data.cpu()
        return gzip.compress(data.numpy().tobytes(), compresslevel=9)

    def _compress_lzma_cpu(self, data: torch.Tensor) -> bytes:
        """Compress using lzma on CPU."""
        if data.is_cuda:
            data = data.cpu()
        return lzma.compress(data.numpy().tobytes(), preset=9)

    def _compress_bz2_cpu(self, data: torch.Tensor) -> bytes:
        """Compress using bz2 on CPU."""
        if data.is_cuda:
            data = data.cpu()
        return bz2.compress(data.numpy().tobytes(), compresslevel=9)

    def _compress_zipnn_cpu(self, data: torch.Tensor) -> bytes:
        """Compress using ZipNN on CPU."""
        if not ZIPNN_AVAILABLE or self.zipnn_compressor is None:
            raise RuntimeError("zipnn not available")

        if data.is_cuda:
            data = data.cpu()

        # ZipNN compression
        compressed = self.zipnn_compressor.compress(data.numpy())
        return compressed

    def _compress_zipnn_gpu(self, data: torch.Tensor) -> bytes:
        """Compress using ZipNN on GPU."""
        if not ZIPNN_AVAILABLE or self.zipnn_compressor is None:
            raise RuntimeError("zipnn not available")

        # Convert to CPU numpy array (ZipNN may not support GPU tensors directly)
        if data.is_cuda:
            data_cpu = data.cpu()
        else:
            data_cpu = data

        # ZipNN compression (CPU-based)
        compressed = self.zipnn_compressor.compress(data_cpu.numpy())
        return compressed

    def _get_gpu_memory_usage(self) -> float:
        """Get current GPU memory usage in MB."""
        if self.device == 'cuda':
            return torch.cuda.memory_allocated() / 1024 / 1024
        return 0.0

    def _get_cpu_memory_usage(self) -> float:
        """Get current CPU memory usage in MB."""
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024

    def benchmark_single(
        self,
        data: torch.Tensor,
        compressor_name: str,
        num_runs: int = 3,
        warmup_runs: int = 1
    ) -> Dict[str, float]:
        """
        Benchmark a single compressor on data.

        Args:
            data: Input data tensor (CPU or GPU)
            compressor_name: Name of compression method
            num_runs: Number of runs for timing
            warmup_runs: Number of warmup runs

        Returns:
            Dictionary of benchmark metrics
        """
        if compressor_name not in self.compressors:
            raise ValueError(f"Unknown compressor: {compressor_name}")

        compressor = self.compressors[compressor_name]

        # Ensure data is on correct device
        use_gpu = 'gpu' in compressor_name
        if use_gpu and not data.is_cuda:
            data = data.cuda()
        elif not use_gpu and data.is_cuda:
            data = data.cpu()

        original_size = data.element_size() * data.nelement()

        # Warmup runs
        for _ in range(warmup_runs):
            if use_gpu:
                torch.cuda.synchronize()
            _ = compressor(data)
            if use_gpu:
                torch.cuda.synchronize()

        compression_times = []
        compressed_sizes = []
        gpu_memory_usages = []
        cpu_memory_usages = []

        for _ in range(num_runs):
            # Clear GPU cache
            if use_gpu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            # Measure memory before
            gpu_mem_before = self._get_gpu_memory_usage()
            cpu_mem_before = self._get_cpu_memory_usage()

            # Compress and time
            if use_gpu:
                torch.cuda.synchronize()

            start_time = time.perf_counter()
            compressed = compressor(data)

            if use_gpu:
                torch.cuda.synchronize()

            end_time = time.perf_counter()

            # Measure memory after
            gpu_mem_after = self._get_gpu_memory_usage()
            cpu_mem_after = self._get_cpu_memory_usage()

            compression_times.append(end_time - start_time)
            compressed_sizes.append(len(compressed))
            gpu_memory_usages.append(gpu_mem_after - gpu_mem_before)
            cpu_memory_usages.append(cpu_mem_after - cpu_mem_before)

        # Calculate statistics
        avg_time = np.mean(compression_times)
        std_time = np.std(compression_times)
        avg_compressed_size = np.mean(compressed_sizes)
        avg_gpu_memory = np.mean(gpu_memory_usages)
        avg_cpu_memory = np.mean(cpu_memory_usages)

        compression_ratio = original_size / avg_compressed_size
        throughput = (original_size / 1024 / 1024) / avg_time  # MB/s

        return {
            'compressor': compressor_name,
            'device': 'GPU' if use_gpu else 'CPU',
            'original_size_mb': original_size / 1024 / 1024,
            'compressed_size_mb': avg_compressed_size / 1024 / 1024,
            'compression_ratio': compression_ratio,
            'avg_time_sec': avg_time,
            'std_time_sec': std_time,
            'throughput_mbps': throughput,
            'gpu_memory_mb': avg_gpu_memory,
            'cpu_memory_mb': avg_cpu_memory,
            'num_runs': num_runs
        }

    def benchmark_all(
        self,
        data: torch.Tensor,
        data_name: str,
        compressors: Optional[List[str]] = None,
        num_runs: int = 3
    ) -> pd.DataFrame:
        """
        Benchmark all available compressors on data.

        Args:
            data: Input data tensor
            data_name: Name/description of data
            compressors: List of compressor names (None = all)
            num_runs: Number of runs per compressor

        Returns:
            DataFrame with benchmark results
        """
        if compressors is None:
            compressors = list(self.compressors.keys())

        results = []

        print(f"\n{'='*80}")
        print(f"Benchmarking '{data_name}'")
        print(f"Shape: {data.shape}, dtype: {data.dtype}")
        print(f"Original size: {data.element_size() * data.nelement() / 1024 / 1024:.2f} MB")
        print(f"Device: {data.device}")
        print(f"{'='*80}\n")

        for comp_name in compressors:
            try:
                result = self.benchmark_single(data, comp_name, num_runs)
                result['data_name'] = data_name
                result['data_shape'] = str(tuple(data.shape))
                result['data_dtype'] = str(data.dtype)
                results.append(result)

                device_str = result['device']
                print(f"  {comp_name:15s} ({device_str}): "
                      f"ratio={result['compression_ratio']:.2f}x, "
                      f"time={result['avg_time_sec']:.3f}s, "
                      f"throughput={result['throughput_mbps']:.1f} MB/s")

                if result['gpu_memory_mb'] > 0:
                    print(f"                         GPU mem: {result['gpu_memory_mb']:.1f} MB")

            except Exception as e:
                print(f"  {comp_name:15s}: ERROR - {e}")

        df = pd.DataFrame(results)
        self.results.extend(results)

        return df

    def compare_cpu_gpu(
        self,
        data: torch.Tensor,
        data_name: str = "test_data",
        num_runs: int = 5
    ) -> pd.DataFrame:
        """
        Compare CPU vs GPU performance for ZipNN.

        Args:
            data: Input data tensor
            data_name: Name of dataset
            num_runs: Number of runs

        Returns:
            Comparison DataFrame
        """
        if not ZIPNN_AVAILABLE:
            raise RuntimeError("ZipNN not available")

        results = []

        # CPU benchmark
        print("\n" + "="*80)
        print("CPU Benchmark")
        print("="*80)
        cpu_result = self.benchmark_single(
            data.cpu(), 'zipnn_cpu', num_runs=num_runs
        )
        cpu_result['data_name'] = data_name
        results.append(cpu_result)

        # GPU benchmark
        if self.device == 'cuda':
            print("\n" + "="*80)
            print("GPU Benchmark")
            print("="*80)
            gpu_result = self.benchmark_single(
                data.cuda(), 'zipnn_gpu', num_runs=num_runs
            )
            gpu_result['data_name'] = data_name
            results.append(gpu_result)

            # Calculate speedup
            speedup = cpu_result['avg_time_sec'] / gpu_result['avg_time_sec']
            print(f"\n{'='*80}")
            print(f"GPU Speedup: {speedup:.2f}x")
            print(f"{'='*80}\n")

        return pd.DataFrame(results)

    def save_results(self, filepath: Path) -> None:
        """Save benchmark results to CSV."""
        if not self.results:
            print("No results to save")
            return

        df = pd.DataFrame(self.results)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(filepath, index=False)
        print(f"✓ Results saved to {filepath}")


if __name__ == "__main__":
    # Example usage
    print("GPU Compression Benchmark Test\n")

    # Initialize
    benchmark = GPUCompressionBenchmark(device='cuda')

    # Generate test data
    print("\nGenerating test data...")
    test_data = torch.randn(2000, 2000, dtype=torch.float32)

    # Run benchmark
    print("\nRunning benchmark...")
    results_df = benchmark.benchmark_all(test_data, "test_normal_data", num_runs=3)

    print("\n" + "="*80)
    print("Results Summary:")
    print("="*80)
    print(results_df[['compressor', 'device', 'compression_ratio',
                      'avg_time_sec', 'throughput_mbps']].to_string(index=False))
