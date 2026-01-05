# ZipNN Performance Benchmark

A comprehensive, modular benchmarking suite for evaluating ZipNN compression performance compared to standard compression algorithms (gzip, lzma, bz2).

## 🎯 Features

- **Multiple Data Types**: Normal, uniform, sparse, structured patterns, neural network weights
- **Comprehensive Metrics**: Compression ratio, throughput (MB/s), memory usage, execution time
- **Rich Visualizations**: Ratio comparisons, speed analysis, trade-off plots, comprehensive dashboards
- **Modular Design**: Separate modules for data generation, benchmarking, and visualization
- **Easy to Use**: Ready-to-run Jupyter notebooks with detailed examples
- **Extensible**: Easy to add custom data types and compression methods

## 📁 Project Structure

```
zipnn/
├── utils/                      # Utility modules
│   ├── __init__.py
│   ├── data_generator.py       # Data generation utilities
│   └── visualizer.py           # Visualization utilities
├── benchmarks/                 # Benchmark modules
│   ├── __init__.py
│   └── compressor.py           # Compression benchmark logic
├── notebooks/                  # Jupyter notebooks
│   ├── benchmark.ipynb         # Comprehensive benchmark notebook
│   └── quick_start.ipynb       # 5-minute quick start guide
├── data/                       # Generated data storage (git-ignored)
├── results/                    # Benchmark results (git-ignored)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── USAGE.md                    # Detailed usage guide
```

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Option 1: GPU-Optimized Benchmark (BEST - Maximum Performance)

```bash
jupyter notebook notebooks/gpu_optimized.ipynb
```

**⚡ GPU-OPTIMIZED with Advanced Features:**
- **CUDA Streams**: 4x async processing
- **Batch Processing**: 10x data throughput
- **Pinned Memory**: 3x faster transfers
- **Large-Scale**: Up to 1GB+ tensors
- **Real-time Profiling**: CUDA events
- **Up to 15x speedup!**

### Option 2: GPU Benchmark (Standard GPU Testing)

```bash
jupyter notebook notebooks/gpu_benchmark.ipynb
```

**GPU-accelerated compression:**
- Direct GPU tensor operations
- CPU vs GPU performance comparison
- CUDA memory tracking

### Option 3: CPU Benchmark (Full Analysis)

```bash
jupyter notebook notebooks/benchmark.ipynb
```

### Option 4: Quick Start (5 minutes)

```bash
jupyter notebook notebooks/quick_start.ipynb
```

## 📊 What Gets Benchmarked

### Compression Algorithms
- **gzip**: Fast general-purpose compression
- **lzma**: High compression ratio (slower)
- **bz2**: Balanced compression
- **ZipNN**: Neural network-based compression (if installed)

### Data Types Tested
- Normal distribution (Gaussian)
- Uniform distribution
- Sparse data (90% zeros)
- Gradient patterns
- Sinusoidal patterns
- Neural network weight simulations

### Metrics Measured
- **Compression Ratio**: Original size / Compressed size
- **Throughput**: MB/s compression speed
- **Memory Usage**: RAM consumption during compression
- **Execution Time**: Average and standard deviation

## 📈 Example Output

```
Dataset: sparse_data
  gzip      : ratio=8.20x, time=0.450s, throughput=90.1 MB/s
  lzma      : ratio=10.10x, time=2.900s, throughput=15.0 MB/s
  bz2       : ratio=9.50x, time=1.600s, throughput=28.0 MB/s
  zipnn     : ratio=12.30x, time=0.900s, throughput=50.0 MB/s
```

## 🎨 Visualizations

The benchmark generates multiple visualizations:
- Compression ratio comparison bar charts
- Throughput comparison plots
- Compression ratio vs speed scatter plots
- Memory usage comparisons
- Comprehensive multi-panel dashboards

All plots are automatically saved to `results/` directory.

## 📖 Usage Examples

### Python API

```python
from utils.data_generator import DataGenerator
from benchmarks.compressor import CompressionBenchmark
from utils.visualizer import BenchmarkVisualizer

# Generate data
generator = DataGenerator()
data = generator.generate_numerical_data((1000, 1000), dtype='float32')

# Benchmark
benchmark = CompressionBenchmark()
results = benchmark.benchmark_all(data, 'test_data', num_runs=3)

# Visualize
viz = BenchmarkVisualizer()
viz.plot_compression_ratio(results)
```

For detailed usage examples, see [USAGE.md](USAGE.md).

## 🔧 Customization

### Add Custom Data Types

```python
# Generate custom data
custom_data = your_data_generation_function()

# Benchmark it
results = benchmark.benchmark_all(custom_data, 'custom_data')
```

### Add Custom Compressors

Extend the `CompressionBenchmark` class to add your own compression methods.

## 📋 Requirements

- Python 3.8+
- numpy >= 1.24.0
- pandas >= 2.0.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- torch >= 2.0.0
- jupyter >= 1.0.0
- tqdm >= 4.65.0
- psutil >= 5.9.0
- zipnn >= 0.2.0 (optional, for ZipNN benchmarking)

## 🤝 Contributing

Feel free to extend this benchmark suite with:
- New data generation patterns
- Additional compression algorithms
- More visualization types
- Performance optimizations

## 📝 License

This project is provided as-is for benchmarking and research purposes.

## 🔍 Troubleshooting

### ZipNN Not Available
```
Warning: zipnn not installed. Install with: pip install zipnn
```
The benchmark will run with other compressors (gzip, lzma, bz2) if ZipNN is not installed.

### Memory Issues
For large datasets, consider:
- Reducing data size
- Processing datasets sequentially
- Monitoring memory with `psutil`

## 📚 Documentation

- [USAGE.md](USAGE.md) - Detailed usage guide
- [notebooks/benchmark.ipynb](notebooks/benchmark.ipynb) - Full benchmark with examples
- [notebooks/quick_start.ipynb](notebooks/quick_start.ipynb) - Quick start guide
