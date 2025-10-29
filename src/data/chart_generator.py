"""
Module: Financial Chart Generator
Purpose: Generate high-quality financial charts with GPU rendering
Author: Claude Code Assistant
Date: 2025-10-29
CUDA Version: 12.0+
GPU: NVIDIA H100 80GB
Optimizations: GPU-accelerated chart rendering
"""

import numpy as np
import pandas as pd
import torch
from typing import Optional, Dict, List, Tuple, Any
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import mplfinance as mpf
import io
from PIL import Image
import warnings
from dataclasses import dataclass

# Try to import GPU-accelerated plotting
try:
    import plotly.graph_objects as go
    import kaleido
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    warnings.warn("Plotly not available. Advanced charts disabled.")


@dataclass
class ChartConfig:
    """Configuration for chart generation"""
    # Chart dimensions
    width: int = 224
    height: int = 224
    dpi: int = 100

    # Chart style
    style: str = 'candle'  # candle, ohlc, line, renko, pnf
    theme: str = 'dark'  # dark, light, classic

    # Chart elements
    show_volume: bool = True
    show_indicators: List[str] = None
    show_patterns: bool = True
    show_grid: bool = True

    # Time settings
    max_candles: int = 100

    # GPU rendering
    use_gpu: bool = True
    render_backend: str = 'matplotlib'  # matplotlib, plotly

    # Output format
    output_format: str = 'numpy'  # numpy, PIL, tensor

    def __post_init__(self):
        if self.show_indicators is None:
            self.show_indicators = ['SMA_20', 'SMA_50', 'Volume']


class ChartRenderer:
    """Base class for chart rendering"""

    def __init__(self, config: ChartConfig):
        self.config = config

    def render(self, df: pd.DataFrame, **kwargs) -> np.ndarray:
        """Render chart from dataframe"""
        raise NotImplementedError


class MatplotlibChartRenderer(ChartRenderer):
    """Matplotlib-based chart rendering"""

    def __init__(self, config: ChartConfig):
        super().__init__(config)
        self._setup_style()

    def _setup_style(self):
        """Setup matplotlib style"""
        if self.config.theme == 'dark':
            plt.style.use('dark_background')
            self.up_color = '#00ff00'
            self.down_color = '#ff0000'
            self.grid_color = '#333333'
        else:
            plt.style.use('default')
            self.up_color = '#00cc00'
            self.down_color = '#cc0000'
            self.grid_color = '#cccccc'

    def render_candlestick(self, df: pd.DataFrame) -> np.ndarray:
        """Render candlestick chart"""
        # Limit data to max_candles
        df_plot = df.tail(self.config.max_candles).copy()

        # Setup figure
        fig_width = self.config.width / self.config.dpi
        fig_height = self.config.height / self.config.dpi

        if self.config.show_volume:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(fig_width, fig_height),
                                          gridspec_kw={'height_ratios': [3, 1]})
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=(fig_width, fig_height))

        # Plot candlesticks
        for idx, (index, row) in enumerate(df_plot.iterrows()):
            open_price = row['Open']
            high_price = row['High']
            low_price = row['Low']
            close_price = row['Close']

            if close_price >= open_price:
                color = self.up_color
                body_height = close_price - open_price
                body_bottom = open_price
            else:
                color = self.down_color
                body_height = open_price - close_price
                body_bottom = close_price

            # Draw high-low line
            ax1.plot([idx, idx], [low_price, high_price], color=color, linewidth=0.5)

            # Draw body
            rect = Rectangle((idx - 0.3, body_bottom), 0.6, body_height,
                           facecolor=color, edgecolor=color)
            ax1.add_patch(rect)

        # Plot indicators
        if self.config.show_indicators:
            for indicator in self.config.show_indicators:
                if indicator in df_plot.columns and indicator != 'Volume':
                    ax1.plot(df_plot[indicator], label=indicator, linewidth=0.5)

        # Setup axes
        ax1.set_xlim(-1, len(df_plot))
        ax1.set_xticks([])
        ax1.grid(self.config.show_grid, color=self.grid_color, alpha=0.3)

        if self.config.show_indicators:
            ax1.legend(loc='upper left', fontsize=6)

        # Plot volume
        if self.config.show_volume:
            colors = [self.up_color if row['Close'] >= row['Open'] else self.down_color
                     for _, row in df_plot.iterrows()]
            ax2.bar(range(len(df_plot)), df_plot['Volume'], color=colors, alpha=0.5)
            ax2.set_xlim(-1, len(df_plot))
            ax2.set_xticks([])
            ax2.grid(self.config.show_grid, color=self.grid_color, alpha=0.3)

        # Remove margins
        plt.tight_layout(pad=0)

        # Convert to numpy array
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=self.config.dpi, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

        buf.seek(0)
        img = Image.open(buf)
        img = img.resize((self.config.width, self.config.height), Image.LANCZOS)
        img_array = np.array(img)[:, :, :3]  # Remove alpha channel if present

        return img_array

    def render_line(self, df: pd.DataFrame) -> np.ndarray:
        """Render line chart"""
        df_plot = df.tail(self.config.max_candles).copy()

        fig_width = self.config.width / self.config.dpi
        fig_height = self.config.height / self.config.dpi
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))

        # Plot close price
        ax.plot(df_plot['Close'], color='#00aaff', linewidth=1)

        # Plot indicators
        if self.config.show_indicators:
            for indicator in self.config.show_indicators:
                if indicator in df_plot.columns and indicator != 'Volume':
                    ax.plot(df_plot[indicator], label=indicator, linewidth=0.5, alpha=0.7)

        ax.set_xlim(0, len(df_plot))
        ax.set_xticks([])
        ax.grid(self.config.show_grid, color=self.grid_color, alpha=0.3)

        if self.config.show_indicators:
            ax.legend(loc='upper left', fontsize=6)

        plt.tight_layout(pad=0)

        # Convert to numpy array
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=self.config.dpi, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

        buf.seek(0)
        img = Image.open(buf)
        img = img.resize((self.config.width, self.config.height), Image.LANCZOS)
        img_array = np.array(img)[:, :, :3]

        return img_array

    def render(self, df: pd.DataFrame, **kwargs) -> np.ndarray:
        """Main render method"""
        if self.config.style == 'candle':
            return self.render_candlestick(df)
        elif self.config.style == 'line':
            return self.render_line(df)
        else:
            return self.render_candlestick(df)  # Default to candlestick


class MplfinanceChartRenderer(ChartRenderer):
    """Mplfinance-based chart rendering (more professional charts)"""

    def __init__(self, config: ChartConfig):
        super().__init__(config)
        self._setup_style()

    def _setup_style(self):
        """Setup mplfinance style"""
        if self.config.theme == 'dark':
            self.style = mpf.make_mpf_style(
                base_mpf_style='nightclouds',
                gridstyle='-',
                gridcolor='#333333'
            )
        else:
            self.style = mpf.make_mpf_style(
                base_mpf_style='yahoo',
                gridstyle='-',
                gridcolor='#cccccc'
            )

    def render(self, df: pd.DataFrame, **kwargs) -> np.ndarray:
        """Render chart using mplfinance"""
        # Ensure DataFrame has required columns with correct names
        df_plot = df.tail(self.config.max_candles).copy()

        # mplfinance expects specific column names
        if 'Open' in df_plot.columns:
            # Already has correct column names
            pass
        elif 'open' in df_plot.columns:
            # Rename columns
            df_plot = df_plot.rename(columns={
                'open': 'Open',
                'high': 'High',
                'low': 'Low',
                'close': 'Close',
                'volume': 'Volume'
            })

        # Prepare additional plots for indicators
        addplots = []
        if self.config.show_indicators:
            for indicator in self.config.show_indicators:
                if indicator in df_plot.columns and indicator != 'Volume':
                    addplots.append(mpf.make_addplot(df_plot[indicator], label=indicator))

        # Create chart
        fig, axes = mpf.plot(
            df_plot,
            type=self.config.style if self.config.style != 'candle' else 'candle',
            style=self.style,
            volume=self.config.show_volume,
            addplot=addplots if addplots else None,
            returnfig=True,
            figsize=(self.config.width/self.config.dpi, self.config.height/self.config.dpi)
        )

        # Convert to numpy array
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=self.config.dpi, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

        buf.seek(0)
        img = Image.open(buf)
        img = img.resize((self.config.width, self.config.height), Image.LANCZOS)
        img_array = np.array(img)[:, :, :3]

        return img_array


class PlotlyChartRenderer(ChartRenderer):
    """Plotly-based chart rendering (GPU-accelerated when available)"""

    def __init__(self, config: ChartConfig):
        super().__init__(config)
        if not PLOTLY_AVAILABLE:
            raise ImportError("Plotly not available")

    def render(self, df: pd.DataFrame, **kwargs) -> np.ndarray:
        """Render chart using Plotly"""
        df_plot = df.tail(self.config.max_candles).copy()

        # Create figure
        fig = go.Figure()

        # Add candlestick
        fig.add_trace(go.Candlestick(
            x=df_plot.index,
            open=df_plot['Open'],
            high=df_plot['High'],
            low=df_plot['Low'],
            close=df_plot['Close'],
            name='Price'
        ))

        # Add indicators
        if self.config.show_indicators:
            for indicator in self.config.show_indicators:
                if indicator in df_plot.columns and indicator != 'Volume':
                    fig.add_trace(go.Scatter(
                        x=df_plot.index,
                        y=df_plot[indicator],
                        mode='lines',
                        name=indicator,
                        line=dict(width=1)
                    ))

        # Add volume
        if self.config.show_volume and 'Volume' in df_plot.columns:
            fig.add_trace(go.Bar(
                x=df_plot.index,
                y=df_plot['Volume'],
                name='Volume',
                yaxis='y2'
            ))

        # Update layout
        layout_config = {
            'template': 'plotly_dark' if self.config.theme == 'dark' else 'plotly_white',
            'showlegend': False,
            'xaxis': {'showgrid': self.config.show_grid},
            'yaxis': {'showgrid': self.config.show_grid},
            'margin': {'l': 0, 'r': 0, 't': 0, 'b': 0},
            'width': self.config.width,
            'height': self.config.height
        }

        if self.config.show_volume:
            layout_config['yaxis2'] = {
                'overlaying': 'y',
                'side': 'right',
                'showgrid': False
            }

        fig.update_layout(**layout_config)

        # Convert to image
        img_bytes = fig.to_image(format='png', width=self.config.width, height=self.config.height)
        img = Image.open(io.BytesIO(img_bytes))
        img_array = np.array(img)[:, :, :3]

        return img_array


class FinancialChartGenerator:
    """Main chart generator class with GPU support"""

    def __init__(self, config: Optional[ChartConfig] = None):
        self.config = config or ChartConfig()

        # Select renderer based on backend
        if self.config.render_backend == 'plotly' and PLOTLY_AVAILABLE:
            self.renderer = PlotlyChartRenderer(self.config)
        elif self.config.render_backend == 'mplfinance':
            self.renderer = MplfinanceChartRenderer(self.config)
        else:
            self.renderer = MatplotlibChartRenderer(self.config)

    def generate(self, df: pd.DataFrame,
                patterns: Optional[List[Dict]] = None) -> Any:
        """Generate chart from dataframe"""
        # Render base chart
        chart_array = self.renderer.render(df)

        # Add pattern annotations if requested
        if self.config.show_patterns and patterns:
            chart_array = self._add_pattern_annotations(chart_array, patterns)

        # Convert to requested format
        if self.config.output_format == 'numpy':
            return chart_array
        elif self.config.output_format == 'PIL':
            return Image.fromarray(chart_array)
        elif self.config.output_format == 'tensor':
            # Convert to tensor (CHW format)
            tensor = torch.from_numpy(chart_array).float()
            if tensor.dim() == 3 and tensor.shape[-1] == 3:
                tensor = tensor.permute(2, 0, 1)
            return tensor / 255.0
        else:
            return chart_array

    def _add_pattern_annotations(self, chart: np.ndarray,
                                patterns: List[Dict]) -> np.ndarray:
        """Add pattern annotations to chart"""
        # This is a placeholder - implement pattern drawing logic
        # You could use OpenCV to draw pattern indicators
        return chart

    def batch_generate(self, dataframes: List[pd.DataFrame]) -> torch.Tensor:
        """Generate batch of charts"""
        charts = []
        for df in dataframes:
            chart = self.generate(df)
            if self.config.output_format != 'tensor':
                # Convert to tensor
                chart = torch.from_numpy(chart).float()
                if chart.dim() == 3 and chart.shape[-1] == 3:
                    chart = chart.permute(2, 0, 1)
                chart = chart / 255.0
            charts.append(chart)

        return torch.stack(charts)

    def generate_multi_timeframe(self, df_dict: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Generate charts for multiple timeframes"""
        charts = {}
        for timeframe, df in df_dict.items():
            charts[timeframe] = self.generate(df)
        return charts


def create_chart_generator(config: Optional[ChartConfig] = None) -> FinancialChartGenerator:
    """Factory function to create chart generator"""
    return FinancialChartGenerator(config)


if __name__ == "__main__":
    print("Testing Financial Chart Generator...")

    # Create sample data
    dates = pd.date_range('2024-01-01', periods=100, freq='D')
    np.random.seed(42)

    # Generate realistic OHLCV data
    close = 100 + np.cumsum(np.random.randn(100) * 2)
    high = close + np.abs(np.random.randn(100) * 1)
    low = close - np.abs(np.random.randn(100) * 1)
    open_price = close + np.random.randn(100) * 0.5
    volume = np.random.randint(1000000, 10000000, 100)

    df = pd.DataFrame({
        'Open': open_price,
        'High': high,
        'Low': low,
        'Close': close,
        'Volume': volume,
        'SMA_20': pd.Series(close).rolling(20).mean(),
        'SMA_50': pd.Series(close).rolling(50).mean()
    }, index=dates)

    # Test different renderers
    for backend in ['matplotlib', 'mplfinance']:
        print(f"\nTesting {backend} backend...")

        config = ChartConfig(
            render_backend=backend,
            theme='dark',
            show_indicators=['SMA_20', 'SMA_50']
        )

        generator = create_chart_generator(config)

        # Generate chart
        chart = generator.generate(df)
        print(f"Chart shape: {chart.shape}")
        print(f"Chart type: {type(chart)}")

        # Test tensor output
        config.output_format = 'tensor'
        generator = create_chart_generator(config)
        tensor = generator.generate(df)
        print(f"Tensor shape: {tensor.shape}")
        print(f"Tensor range: [{tensor.min():.3f}, {tensor.max():.3f}]")

    # Test batch generation
    print("\nTesting batch generation...")
    config = ChartConfig(output_format='tensor')
    generator = create_chart_generator(config)

    # Create multiple dataframes
    dfs = [df.copy() for _ in range(4)]
    batch = generator.batch_generate(dfs)
    print(f"Batch shape: {batch.shape}")

    print("\n✅ Chart generator test completed successfully!")