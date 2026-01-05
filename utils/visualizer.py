"""Visualization utilities for benchmark results."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple


class BenchmarkVisualizer:
    """Visualize compression benchmark results."""

    def __init__(self, style: str = 'seaborn-v0_8-darkgrid'):
        """
        Initialize visualizer.

        Args:
            style: Matplotlib style
        """
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')

        sns.set_palette("husl")
        self.figsize = (12, 6)

    def plot_compression_ratio(
        self,
        df: pd.DataFrame,
        save_path: Optional[Path] = None,
        figsize: Optional[Tuple[int, int]] = None
    ) -> None:
        """
        Plot compression ratios for different compressors.

        Args:
            df: Benchmark results DataFrame
            save_path: Optional path to save figure
            figsize: Figure size tuple
        """
        if figsize is None:
            figsize = self.figsize

        fig, ax = plt.subplots(figsize=figsize)

        # Group by compressor and data type
        pivot = df.pivot_table(
            values='compression_ratio',
            index='data_name',
            columns='compressor',
            aggfunc='mean'
        )

        pivot.plot(kind='bar', ax=ax, width=0.8)

        ax.set_xlabel('Data Type', fontsize=12, fontweight='bold')
        ax.set_ylabel('Compression Ratio', fontsize=12, fontweight='bold')
        ax.set_title('Compression Ratio Comparison', fontsize=14, fontweight='bold')
        ax.legend(title='Compressor', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")

        plt.show()

    def plot_throughput(
        self,
        df: pd.DataFrame,
        save_path: Optional[Path] = None,
        figsize: Optional[Tuple[int, int]] = None
    ) -> None:
        """
        Plot compression throughput.

        Args:
            df: Benchmark results DataFrame
            save_path: Optional path to save figure
            figsize: Figure size tuple
        """
        if figsize is None:
            figsize = self.figsize

        fig, ax = plt.subplots(figsize=figsize)

        # Group by compressor
        grouped = df.groupby('compressor')['throughput_mbps'].mean().sort_values(ascending=False)

        colors = sns.color_palette("husl", len(grouped))
        bars = ax.barh(range(len(grouped)), grouped.values, color=colors)

        ax.set_yticks(range(len(grouped)))
        ax.set_yticklabels(grouped.index)
        ax.set_xlabel('Throughput (MB/s)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Compressor', fontsize=12, fontweight='bold')
        ax.set_title('Compression Throughput Comparison', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, grouped.values)):
            ax.text(value + 0.5, i, f'{value:.1f}', va='center', fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")

        plt.show()

    def plot_ratio_vs_speed(
        self,
        df: pd.DataFrame,
        save_path: Optional[Path] = None,
        figsize: Optional[Tuple[int, int]] = None
    ) -> None:
        """
        Plot compression ratio vs speed trade-off.

        Args:
            df: Benchmark results DataFrame
            save_path: Optional path to save figure
            figsize: Figure size tuple
        """
        if figsize is None:
            figsize = self.figsize

        fig, ax = plt.subplots(figsize=figsize)

        # Aggregate by compressor
        grouped = df.groupby('compressor').agg({
            'compression_ratio': 'mean',
            'throughput_mbps': 'mean'
        }).reset_index()

        # Scatter plot
        for idx, row in grouped.iterrows():
            ax.scatter(
                row['throughput_mbps'],
                row['compression_ratio'],
                s=200,
                alpha=0.6,
                label=row['compressor']
            )
            ax.annotate(
                row['compressor'],
                (row['throughput_mbps'], row['compression_ratio']),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=10
            )

        ax.set_xlabel('Throughput (MB/s)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Compression Ratio', fontsize=12, fontweight='bold')
        ax.set_title('Compression Ratio vs Speed Trade-off', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Add reference lines
        ax.axhline(y=grouped['compression_ratio'].mean(), color='gray', linestyle='--', alpha=0.5, label='Avg Ratio')
        ax.axvline(x=grouped['throughput_mbps'].mean(), color='gray', linestyle='--', alpha=0.5, label='Avg Speed')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")

        plt.show()

    def plot_memory_usage(
        self,
        df: pd.DataFrame,
        save_path: Optional[Path] = None,
        figsize: Optional[Tuple[int, int]] = None
    ) -> None:
        """
        Plot memory usage comparison.

        Args:
            df: Benchmark results DataFrame
            save_path: Optional path to save figure
            figsize: Figure size tuple
        """
        if figsize is None:
            figsize = self.figsize

        fig, ax = plt.subplots(figsize=figsize)

        # Group by compressor and data type
        pivot = df.pivot_table(
            values='memory_usage_mb',
            index='data_name',
            columns='compressor',
            aggfunc='mean'
        )

        pivot.plot(kind='bar', ax=ax, width=0.8)

        ax.set_xlabel('Data Type', fontsize=12, fontweight='bold')
        ax.set_ylabel('Memory Usage (MB)', fontsize=12, fontweight='bold')
        ax.set_title('Memory Usage Comparison', fontsize=14, fontweight='bold')
        ax.legend(title='Compressor', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")

        plt.show()

    def plot_comprehensive_dashboard(
        self,
        df: pd.DataFrame,
        save_path: Optional[Path] = None
    ) -> None:
        """
        Create comprehensive dashboard with multiple plots.

        Args:
            df: Benchmark results DataFrame
            save_path: Optional path to save figure
        """
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

        # 1. Compression Ratio
        ax1 = fig.add_subplot(gs[0, 0])
        pivot_ratio = df.pivot_table(
            values='compression_ratio',
            index='data_name',
            columns='compressor',
            aggfunc='mean'
        )
        pivot_ratio.plot(kind='bar', ax=ax1, width=0.8)
        ax1.set_title('Compression Ratio', fontweight='bold')
        ax1.set_ylabel('Ratio')
        ax1.legend(title='Compressor', fontsize=8)
        ax1.grid(True, alpha=0.3)

        # 2. Throughput
        ax2 = fig.add_subplot(gs[0, 1])
        throughput = df.groupby('compressor')['throughput_mbps'].mean().sort_values()
        throughput.plot(kind='barh', ax=ax2, color=sns.color_palette("husl", len(throughput)))
        ax2.set_title('Average Throughput', fontweight='bold')
        ax2.set_xlabel('MB/s')
        ax2.grid(True, alpha=0.3, axis='x')

        # 3. Ratio vs Speed
        ax3 = fig.add_subplot(gs[1, 0])
        grouped = df.groupby('compressor').agg({
            'compression_ratio': 'mean',
            'throughput_mbps': 'mean'
        }).reset_index()
        for idx, row in grouped.iterrows():
            ax3.scatter(row['throughput_mbps'], row['compression_ratio'], s=150, alpha=0.6)
            ax3.annotate(row['compressor'], (row['throughput_mbps'], row['compression_ratio']),
                        xytext=(3, 3), textcoords='offset points', fontsize=8)
        ax3.set_title('Ratio vs Speed Trade-off', fontweight='bold')
        ax3.set_xlabel('Throughput (MB/s)')
        ax3.set_ylabel('Compression Ratio')
        ax3.grid(True, alpha=0.3)

        # 4. Memory Usage
        ax4 = fig.add_subplot(gs[1, 1])
        memory = df.groupby('compressor')['memory_usage_mb'].mean().sort_values()
        memory.plot(kind='barh', ax=ax4, color=sns.color_palette("rocket", len(memory)))
        ax4.set_title('Average Memory Usage', fontweight='bold')
        ax4.set_xlabel('MB')
        ax4.grid(True, alpha=0.3, axis='x')

        # 5. Compression Time
        ax5 = fig.add_subplot(gs[2, 0])
        pivot_time = df.pivot_table(
            values='avg_time_sec',
            index='data_name',
            columns='compressor',
            aggfunc='mean'
        )
        pivot_time.plot(kind='bar', ax=ax5, width=0.8)
        ax5.set_title('Compression Time', fontweight='bold')
        ax5.set_ylabel('Time (seconds)')
        ax5.legend(title='Compressor', fontsize=8)
        ax5.grid(True, alpha=0.3)

        # 6. Summary Table
        ax6 = fig.add_subplot(gs[2, 1])
        ax6.axis('off')

        summary = df.groupby('compressor').agg({
            'compression_ratio': 'mean',
            'throughput_mbps': 'mean',
            'memory_usage_mb': 'mean'
        }).round(2)

        table = ax6.table(
            cellText=summary.values,
            rowLabels=summary.index,
            colLabels=['Avg Ratio', 'Avg Speed\n(MB/s)', 'Avg Memory\n(MB)'],
            cellLoc='center',
            loc='center',
            bbox=[0, 0, 1, 1]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        ax6.set_title('Summary Statistics', fontweight='bold', pad=20)

        fig.suptitle('Compression Benchmark Dashboard', fontsize=16, fontweight='bold')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved dashboard to {save_path}")

        plt.show()

    def plot_size_scaling(
        self,
        df: pd.DataFrame,
        save_path: Optional[Path] = None,
        figsize: Optional[Tuple[int, int]] = None
    ) -> None:
        """
        Plot how compression performance scales with data size.

        Args:
            df: Benchmark results DataFrame
            save_path: Optional path to save figure
            figsize: Figure size tuple
        """
        if figsize is None:
            figsize = self.figsize

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Compression ratio vs size
        for compressor in df['compressor'].unique():
            comp_data = df[df['compressor'] == compressor].sort_values('original_size_mb')
            ax1.plot(
                comp_data['original_size_mb'],
                comp_data['compression_ratio'],
                marker='o',
                label=compressor
            )

        ax1.set_xlabel('Original Size (MB)', fontweight='bold')
        ax1.set_ylabel('Compression Ratio', fontweight='bold')
        ax1.set_title('Compression Ratio vs Data Size', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Throughput vs size
        for compressor in df['compressor'].unique():
            comp_data = df[df['compressor'] == compressor].sort_values('original_size_mb')
            ax2.plot(
                comp_data['original_size_mb'],
                comp_data['throughput_mbps'],
                marker='o',
                label=compressor
            )

        ax2.set_xlabel('Original Size (MB)', fontweight='bold')
        ax2.set_ylabel('Throughput (MB/s)', fontweight='bold')
        ax2.set_title('Throughput vs Data Size', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")

        plt.show()


if __name__ == "__main__":
    # Example usage with sample data
    sample_data = {
        'compressor': ['gzip', 'lzma', 'bz2', 'zipnn'] * 3,
        'data_name': ['normal'] * 4 + ['sparse'] * 4 + ['gradient'] * 4,
        'compression_ratio': [2.1, 2.8, 2.5, 3.5, 8.2, 10.1, 9.5, 12.3, 5.1, 6.2, 5.8, 7.1],
        'throughput_mbps': [85, 12, 25, 45, 90, 15, 28, 50, 88, 13, 26, 48],
        'memory_usage_mb': [15, 25, 18, 22, 16, 28, 20, 24, 15, 26, 19, 23],
        'avg_time_sec': [0.5, 3.2, 1.8, 1.1, 0.45, 2.9, 1.6, 0.9, 0.48, 3.0, 1.7, 1.0],
        'original_size_mb': [50] * 12
    }

    df = pd.DataFrame(sample_data)
    viz = BenchmarkVisualizer()

    print("Generating sample plots...")
    viz.plot_compression_ratio(df)
    viz.plot_throughput(df)
    viz.plot_ratio_vs_speed(df)
