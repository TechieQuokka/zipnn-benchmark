# Usage Guide

## Installation

```bash
# Clone or navigate to the project directory
cd zipnn

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Option 1: Quick Start Notebook (5 minutes)

```bash
jupyter notebook notebooks/quick_start.ipynb
```

This provides a minimal example to get started quickly.

### Option 2: Full Benchmark (Complete Analysis)

```bash
jupyter notebook notebooks/benchmark.ipynb
```

This runs comprehensive benchmarks with detailed analysis and visualizations.

## Using the Modules

### 1. Data Generation

```python
from utils.data_generator import DataGenerator

# Initialize
generator = DataGenerator(seed=42)

# Generate different data types
normal_data = generator.generate_numerical_data(
    shape=(1000, 1000),
    dtype='float32',
    distribution='normal'
)

sparse_data = generator.generate_sparse_data(
    shape=(1000, 1000),
    sparsity=0.9,  # 90% zeros
    dtype='float32'
)

gradient_data = generator.generate_structured_data(
    shape=(1000, 1000),
    pattern='gradient',
    dtype='float32'
)

# Generate neural network weights
layer_sizes = [(1000, 500), (500, 250)]
weights = generator.generate_model_weights(layer_sizes)
```

### 2. Compression Benchmarking

```python
from benchmarks.compressor import CompressionBenchmark
import numpy as np

# Initialize benchmark
benchmark = CompressionBenchmark()

# Generate test data
data = np.random.randn(1000, 1000).astype('float32')

# Benchmark single compressor
result = benchmark.benchmark_single(
    data,
    compressor_name='gzip',
    num_runs=3
)
print(result)

# Benchmark all compressors
results_df = benchmark.benchmark_all(
    data,
    data_name='my_data',
    num_runs=3
)
print(results_df)

# Compare against baseline
comparison = benchmark.compare_compressors(
    data,
    baseline='gzip'
)
print(comparison)

# Save results
benchmark.save_results(Path('results/benchmark_results.csv'))
```

### 3. Visualization

```python
from utils.visualizer import BenchmarkVisualizer
import pandas as pd

# Initialize visualizer
viz = BenchmarkVisualizer()

# Load or use existing results DataFrame
results_df = pd.read_csv('results/benchmark_results.csv')

# Plot compression ratios
viz.plot_compression_ratio(
    results_df,
    save_path='results/compression_ratio.png'
)

# Plot throughput comparison
viz.plot_throughput(
    results_df,
    save_path='results/throughput.png'
)

# Plot ratio vs speed trade-off
viz.plot_ratio_vs_speed(
    results_df,
    save_path='results/ratio_vs_speed.png'
)

# Plot memory usage
viz.plot_memory_usage(
    results_df,
    save_path='results/memory_usage.png'
)

# Create comprehensive dashboard
viz.plot_comprehensive_dashboard(
    results_df,
    save_path='results/dashboard.png'
)
```

## Customization

### Custom Data Types

```python
# Generate custom data
custom_data = np.load('my_data.npy')

# Or create programmatically
custom_data = np.random.exponential(1.0, (2000, 2000)).astype('float32')

# Benchmark
results = benchmark.benchmark_all(custom_data, 'custom_data')
```

### Custom Compressors

Add custom compression methods by extending the `CompressionBenchmark` class:

```python
class MyBenchmark(CompressionBenchmark):
    def _compress_my_method(self, data):
        # Your compression logic
        compressed = your_compression_function(data)
        return compressed

# Use
my_benchmark = MyBenchmark()
my_benchmark.compressors['my_method'] = my_benchmark._compress_my_method
```

### Batch Processing

```python
# Generate multiple datasets
data_dict = {
    'normal': generator.generate_numerical_data((1000, 1000)),
    'sparse': generator.generate_sparse_data((1000, 1000)),
    'gradient': generator.generate_structured_data((1000, 1000)),
}

# Benchmark all at once
results = benchmark.benchmark_suite(
    data_dict,
    compressors=['gzip', 'lzma', 'zipnn'],
    num_runs=5
)
```

## Output Files

### Data Directory
- `data/*.npy` - Generated test datasets (numpy arrays)

### Results Directory
- `results/benchmark_results.csv` - Detailed benchmark results
- `results/summary_statistics.csv` - Aggregated statistics
- `results/*.png` - Visualization plots

## Performance Tips

1. **Number of Runs**: Use `num_runs=3` for quick tests, `num_runs=5+` for stable results
2. **Data Size**: Start with small datasets (1-10 MB) for testing
3. **Memory**: Monitor memory usage for large datasets
4. **Parallel Processing**: Results are single-threaded by default

## Troubleshooting

### ZipNN Not Available
```
Warning: zipnn not installed. Install with: pip install zipnn
```
Solution: `pip install zipnn`

### Memory Issues
If you run out of memory with large datasets:
- Reduce data size
- Process datasets sequentially
- Close other applications

### Import Errors
Ensure you're running from the correct directory:
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
```

## Advanced Usage

### Custom Analysis

```python
# Filter results
high_ratio = results_df[results_df['compression_ratio'] > 5.0]

# Statistical analysis
import scipy.stats as stats
correlation = stats.pearsonr(
    results_df['compression_ratio'],
    results_df['throughput_mbps']
)

# Export for external analysis
results_df.to_excel('results/analysis.xlsx')
results_df.to_json('results/analysis.json')
```

### Integration with Training Pipelines

```python
# Example: Compress model checkpoints
import torch

# Save model
model = MyModel()
torch.save(model.state_dict(), 'model.pt')

# Load and benchmark compression
checkpoint = torch.load('model.pt')
weights = checkpoint['layer.weight'].cpu().numpy()

results = benchmark.benchmark_all(weights, 'model_weights')
```
