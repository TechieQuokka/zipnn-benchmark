"""GPU optimization utilities for compression benchmarks."""

import time
import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from contextlib import contextmanager


class GPUOptimizer:
    """GPU optimization utilities for high-performance compression."""

    def __init__(self, device: str = 'cuda'):
        """
        Initialize GPU optimizer.

        Args:
            device: Device to use
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.streams = []

        if self.device == 'cuda':
            # Create CUDA streams for async operations
            self.streams = [torch.cuda.Stream() for _ in range(4)]
            print(f"✓ GPU Optimizer initialized with {len(self.streams)} CUDA streams")

    @contextmanager
    def cuda_timer(self):
        """
        CUDA timer context manager for accurate GPU timing.

        Yields:
            Elapsed time in seconds
        """
        if self.device == 'cuda':
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            start_event.record()
            yield lambda: start_event.elapsed_time(end_event) / 1000.0  # Convert to seconds
            end_event.record()
            torch.cuda.synchronize()
        else:
            start_time = time.perf_counter()
            yield lambda: time.perf_counter() - start_time

    def create_pinned_tensor(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """
        Create CPU tensor with pinned memory for faster GPU transfer.

        Args:
            shape: Tensor shape
            dtype: Data type

        Returns:
            Pinned CPU tensor
        """
        tensor = torch.empty(shape, dtype=dtype, pin_memory=True)
        return tensor

    def batch_transfer_to_gpu(
        self,
        tensors: List[torch.Tensor],
        non_blocking: bool = True
    ) -> List[torch.Tensor]:
        """
        Transfer batch of tensors to GPU efficiently.

        Args:
            tensors: List of CPU tensors
            non_blocking: Use async transfer

        Returns:
            List of GPU tensors
        """
        if self.device != 'cuda':
            return tensors

        gpu_tensors = []
        for i, tensor in enumerate(tensors):
            stream_idx = i % len(self.streams)
            with torch.cuda.stream(self.streams[stream_idx]):
                gpu_tensor = tensor.cuda(non_blocking=non_blocking)
                gpu_tensors.append(gpu_tensor)

        # Synchronize all streams
        for stream in self.streams:
            stream.synchronize()

        return gpu_tensors

    def optimize_dtype(
        self,
        tensor: torch.Tensor,
        use_fp16: bool = False
    ) -> torch.Tensor:
        """
        Optimize tensor dtype for GPU processing.

        Args:
            tensor: Input tensor
            use_fp16: Use FP16 (half precision)

        Returns:
            Optimized tensor
        """
        if use_fp16 and self.device == 'cuda':
            if tensor.dtype == torch.float32:
                return tensor.half()
        return tensor

    def get_optimal_batch_size(
        self,
        tensor_shape: Tuple[int, ...],
        dtype_size: int = 4,  # bytes
        max_memory_fraction: float = 0.7
    ) -> int:
        """
        Calculate optimal batch size based on GPU memory.

        Args:
            tensor_shape: Shape of single tensor
            dtype_size: Size of data type in bytes
            max_memory_fraction: Max fraction of GPU memory to use

        Returns:
            Optimal batch size
        """
        if self.device != 'cuda':
            return 1

        # Get available GPU memory
        total_memory = torch.cuda.get_device_properties(0).total_memory
        available_memory = total_memory * max_memory_fraction

        # Calculate tensor size
        tensor_size = np.prod(tensor_shape) * dtype_size

        # Calculate batch size
        batch_size = int(available_memory // tensor_size)
        return max(1, batch_size)

    def profile_memory(self) -> Dict[str, float]:
        """
        Get detailed GPU memory statistics.

        Returns:
            Memory statistics dictionary
        """
        if self.device != 'cuda':
            return {}

        return {
            'allocated_mb': torch.cuda.memory_allocated() / 1024**2,
            'reserved_mb': torch.cuda.memory_reserved() / 1024**2,
            'max_allocated_mb': torch.cuda.max_memory_allocated() / 1024**2,
            'max_reserved_mb': torch.cuda.max_memory_reserved() / 1024**2,
            'total_mb': torch.cuda.get_device_properties(0).total_memory / 1024**2,
        }

    def optimize_for_inference(self):
        """Enable GPU optimizations for inference."""
        if self.device == 'cuda':
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            print("✓ GPU optimizations enabled (cuDNN benchmark mode)")

    def reset_memory_stats(self):
        """Reset GPU memory statistics."""
        if self.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

    def warmup_gpu(self, iterations: int = 10):
        """
        Warmup GPU for stable benchmarking.

        Args:
            iterations: Number of warmup iterations
        """
        if self.device != 'cuda':
            return

        print(f"Warming up GPU ({iterations} iterations)...")
        dummy = torch.randn(1000, 1000, device='cuda')
        for _ in range(iterations):
            _ = dummy @ dummy
        torch.cuda.synchronize()
        del dummy
        torch.cuda.empty_cache()
        print("✓ GPU warmup complete")


class BatchCompressor:
    """Batch compression for maximum GPU utilization."""

    def __init__(
        self,
        compressor_func,
        optimizer: GPUOptimizer,
        batch_size: Optional[int] = None
    ):
        """
        Initialize batch compressor.

        Args:
            compressor_func: Compression function
            optimizer: GPU optimizer instance
            batch_size: Batch size (auto if None)
        """
        self.compressor_func = compressor_func
        self.optimizer = optimizer
        self.batch_size = batch_size

    def compress_batch(
        self,
        tensors: List[torch.Tensor],
        show_progress: bool = True
    ) -> List[bytes]:
        """
        Compress batch of tensors efficiently.

        Args:
            tensors: List of tensors to compress
            show_progress: Show progress bar

        Returns:
            List of compressed data
        """
        # Auto-detect batch size
        if self.batch_size is None:
            self.batch_size = self.optimizer.get_optimal_batch_size(
                tensors[0].shape,
                dtype_size=tensors[0].element_size()
            )
            print(f"Auto-detected batch size: {self.batch_size}")

        compressed_results = []
        num_batches = (len(tensors) + self.batch_size - 1) // self.batch_size

        for i in range(0, len(tensors), self.batch_size):
            batch = tensors[i:i + self.batch_size]

            # Transfer to GPU
            gpu_batch = self.optimizer.batch_transfer_to_gpu(batch)

            # Compress each in batch
            for tensor in gpu_batch:
                compressed = self.compressor_func(tensor)
                compressed_results.append(compressed)

            # Clear batch
            del gpu_batch
            torch.cuda.empty_cache()

            if show_progress:
                batch_num = i // self.batch_size + 1
                print(f"  Batch {batch_num}/{num_batches} complete")

        return compressed_results


class GPUProfiler:
    """GPU profiling for performance analysis."""

    def __init__(self, device: str = 'cuda'):
        """Initialize GPU profiler."""
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.metrics = []

    @contextmanager
    def profile(self, name: str = "operation"):
        """
        Profile GPU operation.

        Args:
            name: Operation name

        Yields:
            Profiling context
        """
        if self.device != 'cuda':
            start_time = time.perf_counter()
            yield
            elapsed = time.perf_counter() - start_time
            self.metrics.append({
                'name': name,
                'time_sec': elapsed,
                'device': 'CPU'
            })
            return

        # GPU profiling
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        mem_before = torch.cuda.memory_allocated()
        start_event.record()

        yield

        end_event.record()
        torch.cuda.synchronize()

        mem_after = torch.cuda.memory_allocated()
        elapsed = start_event.elapsed_time(end_event) / 1000.0

        self.metrics.append({
            'name': name,
            'time_sec': elapsed,
            'memory_mb': (mem_after - mem_before) / 1024**2,
            'device': 'GPU'
        })

    def get_summary(self) -> Dict:
        """Get profiling summary."""
        if not self.metrics:
            return {}

        total_time = sum(m['time_sec'] for m in self.metrics)

        summary = {
            'total_operations': len(self.metrics),
            'total_time_sec': total_time,
            'operations': self.metrics
        }

        if self.device == 'cuda':
            total_memory = sum(m.get('memory_mb', 0) for m in self.metrics)
            summary['total_memory_mb'] = total_memory

        return summary

    def print_summary(self):
        """Print profiling summary."""
        summary = self.get_summary()

        if not summary:
            print("No profiling data available")
            return

        print("\n" + "="*80)
        print("GPU PROFILING SUMMARY")
        print("="*80)
        print(f"Total Operations: {summary['total_operations']}")
        print(f"Total Time: {summary['total_time_sec']:.3f}s")

        if 'total_memory_mb' in summary:
            print(f"Total Memory Delta: {summary['total_memory_mb']:.1f} MB")

        print("\nPer-Operation Breakdown:")
        print("-"*80)
        for i, op in enumerate(summary['operations'], 1):
            print(f"{i}. {op['name']}: {op['time_sec']:.3f}s", end='')
            if 'memory_mb' in op:
                print(f", Memory: {op['memory_mb']:.1f} MB")
            else:
                print()
        print("="*80)


if __name__ == "__main__":
    # Example usage
    print("GPU Optimizer Test\n")

    optimizer = GPUOptimizer(device='cuda')
    profiler = GPUProfiler(device='cuda')

    # Warmup
    optimizer.warmup_gpu()

    # Test batch transfer
    print("\nTesting batch transfer...")
    cpu_tensors = [torch.randn(1000, 1000) for _ in range(5)]

    with profiler.profile("batch_transfer"):
        gpu_tensors = optimizer.batch_transfer_to_gpu(cpu_tensors)

    print(f"✓ Transferred {len(gpu_tensors)} tensors to GPU")

    # Memory profile
    mem_stats = optimizer.profile_memory()
    print(f"\nGPU Memory Stats:")
    for key, value in mem_stats.items():
        print(f"  {key}: {value:.1f} MB")

    # Print profiling summary
    profiler.print_summary()
