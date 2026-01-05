"""Compression benchmarking utilities."""

import time
import gzip
import lzma
import bz2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import psutil
from tqdm import tqdm

try:
    import zipnn
    ZIPNN_AVAILABLE = True
except ImportError:
    ZIPNN_AVAILABLE = False
    print("Warning: zipnn not installed. Install with: pip install zipnn")


class CompressionBenchmark:
    """Benchmark compression performance for various algorithms."""

    def __init__(self):
        """Initialize compression benchmark."""
        self.results = []
        self.compressors = self._get_available_compressors()

        # Initialize ZipNN compressor
        if ZIPNN_AVAILABLE:
            self.zipnn_compressor = zipnn.ZipNN()
        else:
            self.zipnn_compressor = None

    def _get_available_compressors(self) -> Dict[str, callable]:
        """Get dictionary of available compression methods."""
        compressors = {
            'gzip': self._compress_gzip,
            'lzma': self._compress_lzma,
            'bz2': self._compress_bz2,
        }

        if ZIPNN_AVAILABLE:
            compressors['zipnn'] = self._compress_zipnn

        return compressors

    def _compress_gzip(self, data: np.ndarray) -> bytes:
        """Compress using gzip."""
        return gzip.compress(data.tobytes(), compresslevel=9)

    def _compress_lzma(self, data: np.ndarray) -> bytes:
        """Compress using lzma."""
        return lzma.compress(data.tobytes(), preset=9)

    def _compress_bz2(self, data: np.ndarray) -> bytes:
        """Compress using bz2."""
        return bz2.compress(data.tobytes(), compresslevel=9)

    def _compress_zipnn(self, data: np.ndarray) -> bytes:
        """Compress using ZipNN."""
        if not ZIPNN_AVAILABLE or self.zipnn_compressor is None:
            raise RuntimeError("zipnn not available")

        # Use ZipNN compressor instance
        compressed = self.zipnn_compressor.compress(data)
        return compressed

    def _get_memory_usage(self) -> float:
        """Get current process memory usage in MB."""
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024

    def benchmark_single(
        self,
        data: np.ndarray,
        compressor_name: str,
        num_runs: int = 3
    ) -> Dict[str, float]:
        """
        Benchmark a single compressor on data.

        Args:
            data: Input data array
            compressor_name: Name of compression method
            num_runs: Number of runs for timing

        Returns:
            Dictionary of benchmark metrics
        """
        if compressor_name not in self.compressors:
            raise ValueError(f"Unknown compressor: {compressor_name}")

        compressor = self.compressors[compressor_name]

        original_size = data.nbytes
        compression_times = []
        compressed_sizes = []
        memory_usages = []

        for _ in range(num_runs):
            # Measure memory before
            mem_before = self._get_memory_usage()

            # Compress and time
            start_time = time.perf_counter()
            compressed = compressor(data)
            end_time = time.perf_counter()

            # Measure memory after
            mem_after = self._get_memory_usage()

            compression_times.append(end_time - start_time)
            compressed_sizes.append(len(compressed))
            memory_usages.append(mem_after - mem_before)

        # Calculate statistics
        avg_time = np.mean(compression_times)
        std_time = np.std(compression_times)
        avg_compressed_size = np.mean(compressed_sizes)
        avg_memory = np.mean(memory_usages)

        compression_ratio = original_size / avg_compressed_size
        throughput = (original_size / 1024 / 1024) / avg_time  # MB/s

        return {
            'compressor': compressor_name,
            'original_size_mb': original_size / 1024 / 1024,
            'compressed_size_mb': avg_compressed_size / 1024 / 1024,
            'compression_ratio': compression_ratio,
            'avg_time_sec': avg_time,
            'std_time_sec': std_time,
            'throughput_mbps': throughput,
            'memory_usage_mb': avg_memory,
            'num_runs': num_runs
        }

    def benchmark_all(
        self,
        data: np.ndarray,
        data_name: str,
        compressors: Optional[List[str]] = None,
        num_runs: int = 3
    ) -> pd.DataFrame:
        """
        Benchmark all available compressors on data.

        Args:
            data: Input data array
            data_name: Name/description of data
            compressors: List of compressor names (None = all)
            num_runs: Number of runs per compressor

        Returns:
            DataFrame with benchmark results
        """
        if compressors is None:
            compressors = list(self.compressors.keys())

        results = []

        print(f"\nBenchmarking '{data_name}' ({data.shape}, {data.dtype})")
        print(f"Original size: {data.nbytes / 1024 / 1024:.2f} MB\n")

        for comp_name in tqdm(compressors, desc="Compressors"):
            try:
                result = self.benchmark_single(data, comp_name, num_runs)
                result['data_name'] = data_name
                result['data_shape'] = str(data.shape)
                result['data_dtype'] = str(data.dtype)
                results.append(result)

                print(f"  {comp_name:10s}: "
                      f"ratio={result['compression_ratio']:.2f}x, "
                      f"time={result['avg_time_sec']:.3f}s, "
                      f"throughput={result['throughput_mbps']:.1f} MB/s")

            except Exception as e:
                print(f"  {comp_name:10s}: ERROR - {e}")

        df = pd.DataFrame(results)
        self.results.extend(results)

        return df

    def benchmark_suite(
        self,
        data_dict: Dict[str, np.ndarray],
        compressors: Optional[List[str]] = None,
        num_runs: int = 3
    ) -> pd.DataFrame:
        """
        Benchmark multiple datasets.

        Args:
            data_dict: Dictionary mapping names to data arrays
            compressors: List of compressor names
            num_runs: Number of runs per compressor

        Returns:
            Combined DataFrame with all results
        """
        all_results = []

        for data_name, data in data_dict.items():
            df = self.benchmark_all(data, data_name, compressors, num_runs)
            all_results.append(df)

        combined_df = pd.concat(all_results, ignore_index=True)
        return combined_df

    def save_results(self, filepath: Path) -> None:
        """
        Save benchmark results to CSV.

        Args:
            filepath: Output file path
        """
        if not self.results:
            print("No results to save")
            return

        df = pd.DataFrame(self.results)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(filepath, index=False)
        print(f"Results saved to {filepath}")

    def get_summary(self) -> pd.DataFrame:
        """
        Get summary statistics of all benchmarks.

        Returns:
            Summary DataFrame
        """
        if not self.results:
            return pd.DataFrame()

        df = pd.DataFrame(self.results)

        summary = df.groupby('compressor').agg({
            'compression_ratio': ['mean', 'std', 'min', 'max'],
            'avg_time_sec': ['mean', 'std'],
            'throughput_mbps': ['mean', 'std'],
            'memory_usage_mb': ['mean', 'max']
        }).round(3)

        return summary

    def compare_compressors(
        self,
        data: np.ndarray,
        baseline: str = 'gzip'
    ) -> pd.DataFrame:
        """
        Compare all compressors against baseline.

        Args:
            data: Input data
            baseline: Baseline compressor name

        Returns:
            Comparison DataFrame
        """
        results = {}

        for comp_name in self.compressors.keys():
            result = self.benchmark_single(data, comp_name, num_runs=3)
            results[comp_name] = result

        if baseline not in results:
            raise ValueError(f"Baseline {baseline} not found")

        baseline_ratio = results[baseline]['compression_ratio']
        baseline_time = results[baseline]['avg_time_sec']

        comparison = []
        for comp_name, result in results.items():
            comparison.append({
                'compressor': comp_name,
                'compression_ratio': result['compression_ratio'],
                'ratio_vs_baseline': result['compression_ratio'] / baseline_ratio,
                'time_sec': result['avg_time_sec'],
                'time_vs_baseline': result['avg_time_sec'] / baseline_time,
                'throughput_mbps': result['throughput_mbps']
            })

        return pd.DataFrame(comparison)


if __name__ == "__main__":
    # Example usage
    benchmark = CompressionBenchmark()

    # Generate test data
    test_data = np.random.randn(1000, 1000).astype(np.float32)

    # Run benchmark
    results_df = benchmark.benchmark_all(test_data, "test_normal_data")
    print("\nResults:")
    print(results_df)

    # Get summary
    print("\nSummary:")
    print(benchmark.get_summary())
