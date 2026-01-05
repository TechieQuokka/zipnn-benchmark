"""Data generation utilities for compression benchmarks with GPU support."""

import numpy as np
import torch
from typing import Tuple, Dict, List, Optional
from pathlib import Path


class DataGenerator:
    """Generate various types of data for compression benchmarking."""

    def __init__(self, seed: int = 42, device: str = 'cuda'):
        """
        Initialize data generator.

        Args:
            seed: Random seed for reproducibility
            device: Device to use ('cuda' or 'cpu')
        """
        self.seed = seed
        self.device = device if torch.cuda.is_available() else 'cpu'

        np.random.seed(seed)
        torch.manual_seed(seed)

        if self.device == 'cuda':
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            print(f"✓ GPU data generator initialized: {torch.cuda.get_device_name(0)}")

    def generate_numerical_data(
        self,
        shape: Tuple[int, ...],
        dtype: str = 'float32',
        distribution: str = 'normal'
    ) -> np.ndarray:
        """
        Generate numerical data with specified distribution.

        Args:
            shape: Shape of output array
            dtype: Data type ('float32', 'float16', 'int32', etc.)
            distribution: Distribution type ('normal', 'uniform', 'exponential')

        Returns:
            Generated numerical array
        """
        if distribution == 'normal':
            data = np.random.randn(*shape)
        elif distribution == 'uniform':
            data = np.random.uniform(-1, 1, shape)
        elif distribution == 'exponential':
            data = np.random.exponential(1.0, shape)
        else:
            raise ValueError(f"Unknown distribution: {distribution}")

        return data.astype(dtype)

    def generate_sparse_data(
        self,
        shape: Tuple[int, ...],
        sparsity: float = 0.9,
        dtype: str = 'float32'
    ) -> np.ndarray:
        """
        Generate sparse data (mostly zeros).

        Args:
            shape: Shape of output array
            sparsity: Fraction of zeros (0.0 to 1.0)
            dtype: Data type

        Returns:
            Sparse array
        """
        data = np.random.randn(*shape).astype(dtype)
        mask = np.random.random(shape) < sparsity
        data[mask] = 0
        return data

    def generate_structured_data(
        self,
        shape: Tuple[int, ...],
        pattern: str = 'gradient',
        dtype: str = 'float32'
    ) -> np.ndarray:
        """
        Generate structured/patterned data.

        Args:
            shape: Shape of output array
            pattern: Pattern type ('gradient', 'sinusoidal', 'checkerboard')
            dtype: Data type

        Returns:
            Structured array
        """
        if pattern == 'gradient':
            # Linear gradient
            data = np.linspace(0, 1, np.prod(shape)).reshape(shape)
        elif pattern == 'sinusoidal':
            # Sinusoidal pattern
            x = np.linspace(0, 4*np.pi, np.prod(shape))
            data = np.sin(x).reshape(shape)
        elif pattern == 'checkerboard':
            # Checkerboard pattern
            data = np.indices(shape).sum(axis=0) % 2
        else:
            raise ValueError(f"Unknown pattern: {pattern}")

        return data.astype(dtype)

    def generate_model_weights(
        self,
        layers: List[Tuple[int, int]],
        dtype: str = 'float32'
    ) -> Dict[str, np.ndarray]:
        """
        Generate synthetic neural network weights.

        Args:
            layers: List of (input_dim, output_dim) tuples
            dtype: Data type

        Returns:
            Dictionary of layer weights
        """
        weights = {}
        for i, (in_dim, out_dim) in enumerate(layers):
            # Xavier initialization
            limit = np.sqrt(6.0 / (in_dim + out_dim))
            weights[f'layer_{i}_weight'] = np.random.uniform(
                -limit, limit, (out_dim, in_dim)
            ).astype(dtype)
            weights[f'layer_{i}_bias'] = np.zeros(out_dim, dtype=dtype)

        return weights

    def generate_tensor_batch(
        self,
        batch_size: int,
        shape: Tuple[int, ...],
        dtype: str = 'float32',
        device: Optional[str] = None
    ) -> torch.Tensor:
        """
        Generate PyTorch tensor batch on GPU.

        Args:
            batch_size: Batch size
            shape: Shape per sample
            dtype: Data type
            device: Device override

        Returns:
            PyTorch tensor on specified device
        """
        full_shape = (batch_size,) + shape
        data = self.generate_numerical_data(full_shape, dtype)
        tensor = torch.from_numpy(data)

        target_device = device or self.device
        if target_device == 'cuda' and torch.cuda.is_available():
            tensor = tensor.cuda()

        return tensor

    def generate_gpu_tensor(
        self,
        shape: Tuple[int, ...],
        dtype: str = 'float32',
        distribution: str = 'normal'
    ) -> torch.Tensor:
        """
        Generate tensor directly on GPU.

        Args:
            shape: Tensor shape
            dtype: Data type
            distribution: Distribution type

        Returns:
            GPU tensor
        """
        torch_dtype = getattr(torch, dtype)

        if self.device == 'cuda':
            if distribution == 'normal':
                tensor = torch.randn(shape, dtype=torch_dtype, device='cuda')
            elif distribution == 'uniform':
                tensor = torch.rand(shape, dtype=torch_dtype, device='cuda') * 2 - 1
            elif distribution == 'exponential':
                tensor = torch.empty(shape, dtype=torch_dtype, device='cuda')
                tensor.exponential_(1.0)
            else:
                raise ValueError(f"Unknown distribution: {distribution}")
        else:
            # Fallback to CPU
            if distribution == 'normal':
                tensor = torch.randn(shape, dtype=torch_dtype)
            elif distribution == 'uniform':
                tensor = torch.rand(shape, dtype=torch_dtype) * 2 - 1
            elif distribution == 'exponential':
                tensor = torch.empty(shape, dtype=torch_dtype)
                tensor.exponential_(1.0)
            else:
                raise ValueError(f"Unknown distribution: {distribution}")

        return tensor

    def generate_sparse_gpu_tensor(
        self,
        shape: Tuple[int, ...],
        sparsity: float = 0.9,
        dtype: str = 'float32'
    ) -> torch.Tensor:
        """
        Generate sparse tensor on GPU.

        Args:
            shape: Tensor shape
            sparsity: Fraction of zeros
            dtype: Data type

        Returns:
            Sparse GPU tensor
        """
        torch_dtype = getattr(torch, dtype)

        if self.device == 'cuda':
            tensor = torch.randn(shape, dtype=torch_dtype, device='cuda')
            mask = torch.rand(shape, device='cuda') < sparsity
            tensor[mask] = 0
        else:
            tensor = torch.randn(shape, dtype=torch_dtype)
            mask = torch.rand(shape) < sparsity
            tensor[mask] = 0

        return tensor

    def save_data(self, data: np.ndarray, filepath: Path) -> None:
        """
        Save generated data to file.

        Args:
            data: Data to save
            filepath: Output file path
        """
        filepath.parent.mkdir(parents=True, exist_ok=True)
        np.save(filepath, data)

    def generate_benchmark_suite(
        self,
        output_dir: Path,
        sizes: List[int] = None
    ) -> Dict[str, Path]:
        """
        Generate a complete suite of benchmark data files.

        Args:
            output_dir: Directory to save generated data
            sizes: List of data sizes (in MB)

        Returns:
            Dictionary mapping data type to file paths
        """
        if sizes is None:
            sizes = [1, 10, 100]  # MB

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        generated_files = {}

        for size_mb in sizes:
            # Calculate shape for target size
            num_elements = (size_mb * 1024 * 1024) // 4  # 4 bytes per float32
            shape = (int(np.sqrt(num_elements)), int(np.sqrt(num_elements)))

            # Generate different data types
            data_types = {
                f'normal_{size_mb}mb': ('normal', 'float32'),
                f'uniform_{size_mb}mb': ('uniform', 'float32'),
                f'sparse_{size_mb}mb': ('sparse', 'float32'),
                f'gradient_{size_mb}mb': ('gradient', 'float32'),
            }

            for name, (dist_or_pattern, dtype) in data_types.items():
                if dist_or_pattern == 'sparse':
                    data = self.generate_sparse_data(shape, dtype=dtype)
                elif dist_or_pattern in ['gradient', 'sinusoidal']:
                    data = self.generate_structured_data(shape, pattern=dist_or_pattern, dtype=dtype)
                else:
                    data = self.generate_numerical_data(shape, dtype=dtype, distribution=dist_or_pattern)

                filepath = output_dir / f'{name}.npy'
                self.save_data(data, filepath)
                generated_files[name] = filepath

                print(f"Generated {name}: {data.shape}, {data.dtype}, {filepath}")

        return generated_files


if __name__ == "__main__":
    # Example usage
    generator = DataGenerator()

    # Generate sample data
    normal_data = generator.generate_numerical_data((1000, 1000), dtype='float32')
    sparse_data = generator.generate_sparse_data((1000, 1000), sparsity=0.95)

    print(f"Normal data: {normal_data.shape}, mean={normal_data.mean():.4f}")
    print(f"Sparse data: {sparse_data.shape}, sparsity={np.mean(sparse_data == 0):.2%}")
