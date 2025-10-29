"""
Module: Financial Data Processor
Purpose: Process financial data with GPU acceleration
Author: Claude Code Assistant
Date: 2025-10-29
CUDA Version: 12.0+
GPU: NVIDIA H100 80GB
Optimizations: CuPy, GPU-accelerated indicators, CUDA-based image processing
"""

import os
import torch
import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple, Any, Union
from dataclasses import dataclass
import warnings
from datetime import datetime, timedelta
import asyncio
import aiohttp
import yfinance as yf
from PIL import Image
import io
import cv2

# Try to import CuPy for GPU acceleration
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
    warnings.warn("CuPy not available. GPU acceleration limited.")

# Try to import technical analysis libraries
try:
    import pandas_ta as ta
    PANDAS_TA_AVAILABLE = True
except ImportError:
    PANDAS_TA_AVAILABLE = False
    warnings.warn("pandas_ta not available. Technical indicators limited.")


@dataclass
class DataConfig:
    """Configuration for data processing"""
    # Data sources
    symbols: List[str] = None
    timeframes: List[str] = None  # ['1h', '1d', '1w', '1m']
    lookback_days: int = 365

    # Chart settings
    chart_width: int = 224
    chart_height: int = 224
    chart_style: str = 'candle'  # candle, line, ohlc
    include_volume: bool = True

    # Technical indicators
    indicators: List[str] = None
    indicator_params: Dict[str, Any] = None

    # GPU settings
    use_gpu: bool = True and CUPY_AVAILABLE
    gpu_device: int = 0
    pin_memory: bool = True

    # Caching
    cache_dir: str = './cache'
    enable_cache: bool = True

    # Preprocessing
    normalize: bool = True
    augment: bool = False
    augmentation_prob: float = 0.5

    def __post_init__(self):
        if self.symbols is None:
            self.symbols = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'NVDA']

        if self.timeframes is None:
            self.timeframes = ['1h', '1d', '1w', '1m']

        if self.indicators is None:
            self.indicators = ['SMA', 'EMA', 'RSI', 'MACD', 'BB', 'ATR', 'STOCH']

        if self.indicator_params is None:
            self.indicator_params = {
                'SMA': {'periods': [20, 50, 200]},
                'EMA': {'periods': [12, 26]},
                'RSI': {'period': 14},
                'MACD': {'fast': 12, 'slow': 26, 'signal': 9},
                'BB': {'period': 20, 'std': 2},
                'ATR': {'period': 14},
                'STOCH': {'k_period': 14, 'd_period': 3}
            }

        # Create cache directory
        if self.enable_cache:
            os.makedirs(self.cache_dir, exist_ok=True)


class GPUTechnicalIndicators:
    """GPU-accelerated technical indicators using CuPy"""

    def __init__(self, use_gpu: bool = True):
        self.use_gpu = use_gpu and CUPY_AVAILABLE
        self.xp = cp if self.use_gpu else np

    def to_gpu(self, data: np.ndarray) -> Union[cp.ndarray, np.ndarray]:
        """Transfer data to GPU if available"""
        if self.use_gpu:
            return cp.asarray(data)
        return data

    def to_cpu(self, data: Union[cp.ndarray, np.ndarray]) -> np.ndarray:
        """Transfer data back to CPU"""
        if self.use_gpu and isinstance(data, cp.ndarray):
            return cp.asnumpy(data)
        return data

    def sma(self, data: np.ndarray, period: int) -> np.ndarray:
        """Simple Moving Average"""
        data_gpu = self.to_gpu(data)
        kernel = self.xp.ones(period) / period

        if len(data) >= period:
            sma_gpu = self.xp.convolve(data_gpu, kernel, mode='valid')
            # Pad to maintain original length
            pad_size = len(data) - len(sma_gpu)
            sma_gpu = self.xp.pad(sma_gpu, (pad_size, 0), mode='constant', constant_values=self.xp.nan)
        else:
            sma_gpu = self.xp.full_like(data_gpu, self.xp.nan)

        return self.to_cpu(sma_gpu)

    def ema(self, data: np.ndarray, period: int) -> np.ndarray:
        """Exponential Moving Average"""
        data_gpu = self.to_gpu(data)
        alpha = 2.0 / (period + 1.0)
        ema = self.xp.zeros_like(data_gpu)

        if len(data) > 0:
            ema[0] = data_gpu[0]
            for i in range(1, len(data)):
                ema[i] = alpha * data_gpu[i] + (1 - alpha) * ema[i - 1]

        return self.to_cpu(ema)

    def rsi(self, data: np.ndarray, period: int = 14) -> np.ndarray:
        """Relative Strength Index"""
        data_gpu = self.to_gpu(data)
        deltas = self.xp.diff(data_gpu)

        gains = self.xp.where(deltas > 0, deltas, 0)
        losses = self.xp.where(deltas < 0, -deltas, 0)

        avg_gains = self.xp.zeros(len(data))
        avg_losses = self.xp.zeros(len(data))

        # Initial averages
        avg_gains[period] = self.xp.mean(gains[:period])
        avg_losses[period] = self.xp.mean(losses[:period])

        # Calculate running averages
        for i in range(period + 1, len(data)):
            avg_gains[i] = (avg_gains[i - 1] * (period - 1) + gains[i - 1]) / period
            avg_losses[i] = (avg_losses[i - 1] * (period - 1) + losses[i - 1]) / period

        rs = self.xp.where(avg_losses != 0, avg_gains / avg_losses, 0)
        rsi = 100 - (100 / (1 + rs))
        rsi[:period] = self.xp.nan

        return self.to_cpu(rsi)

    def macd(self, data: np.ndarray, fast: int = 12, slow: int = 26,
             signal: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """MACD indicator"""
        ema_fast = self.ema(data, fast)
        ema_slow = self.ema(data, slow)

        macd_line = ema_fast - ema_slow
        signal_line = self.ema(macd_line, signal)
        histogram = macd_line - signal_line

        return macd_line, signal_line, histogram

    def bollinger_bands(self, data: np.ndarray, period: int = 20,
                       std_dev: float = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bollinger Bands"""
        sma = self.sma(data, period)
        data_gpu = self.to_gpu(data)
        sma_gpu = self.to_gpu(sma)

        # Calculate rolling standard deviation
        std = self.xp.zeros_like(data_gpu)
        for i in range(period, len(data)):
            std[i] = self.xp.std(data_gpu[i - period:i])

        upper_band = sma_gpu + (std_dev * std)
        lower_band = sma_gpu - (std_dev * std)

        return self.to_cpu(sma_gpu), self.to_cpu(upper_band), self.to_cpu(lower_band)

    def atr(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
            period: int = 14) -> np.ndarray:
        """Average True Range"""
        high_gpu = self.to_gpu(high)
        low_gpu = self.to_gpu(low)
        close_gpu = self.to_gpu(close)

        # Calculate True Range
        tr1 = high_gpu - low_gpu
        tr2 = self.xp.abs(high_gpu - self.xp.roll(close_gpu, 1))
        tr3 = self.xp.abs(low_gpu - self.xp.roll(close_gpu, 1))

        tr = self.xp.maximum(tr1, self.xp.maximum(tr2, tr3))
        tr[0] = high_gpu[0] - low_gpu[0]  # First value

        # Calculate ATR
        atr = self.xp.zeros_like(tr)
        atr[period - 1] = self.xp.mean(tr[:period])

        for i in range(period, len(tr)):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

        return self.to_cpu(atr)


class FinancialDataProcessor:
    """
    Process financial data with GPU acceleration.
    Uses CuPy for GPU-accelerated numpy operations.
    """

    def __init__(self, config: Optional[DataConfig] = None):
        self.config = config or DataConfig()
        self.gpu_indicators = GPUTechnicalIndicators(self.config.use_gpu)

        # Initialize cache
        self._cache = {}

    async def fetch_data_async(self, symbol: str, period: str = "1y",
                              interval: str = "1d") -> Optional[pd.DataFrame]:
        """Asynchronously fetch financial data"""
        try:
            # Use yfinance for data fetching
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)

            if df.empty:
                return None

            # Add symbol column
            df['Symbol'] = symbol

            return df

        except Exception as e:
            warnings.warn(f"Failed to fetch data for {symbol}: {e}")
            return None

    def fetch_data(self, symbol: str, period: str = "1y",
                  interval: str = "1d") -> Optional[pd.DataFrame]:
        """Synchronously fetch financial data"""
        return asyncio.run(self.fetch_data_async(symbol, period, interval))

    async def fetch_multi_symbols_async(self, symbols: List[str],
                                       period: str = "1y",
                                       interval: str = "1d") -> Dict[str, pd.DataFrame]:
        """Fetch data for multiple symbols asynchronously"""
        tasks = []
        for symbol in symbols:
            tasks.append(self.fetch_data_async(symbol, period, interval))

        results = await asyncio.gather(*tasks)

        data_dict = {}
        for symbol, result in zip(symbols, results):
            if result is not None:
                data_dict[symbol] = result

        return data_dict

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators with GPU acceleration"""
        if df.empty:
            return df

        # Use GPU for calculations if available
        close = df['Close'].values
        high = df['High'].values
        low = df['Low'].values
        volume = df['Volume'].values

        # SMA
        for period in self.config.indicator_params['SMA']['periods']:
            df[f'SMA_{period}'] = self.gpu_indicators.sma(close, period)

        # EMA
        for period in self.config.indicator_params['EMA']['periods']:
            df[f'EMA_{period}'] = self.gpu_indicators.ema(close, period)

        # RSI
        df['RSI'] = self.gpu_indicators.rsi(close, self.config.indicator_params['RSI']['period'])

        # MACD
        macd, signal, histogram = self.gpu_indicators.macd(
            close,
            self.config.indicator_params['MACD']['fast'],
            self.config.indicator_params['MACD']['slow'],
            self.config.indicator_params['MACD']['signal']
        )
        df['MACD'] = macd
        df['MACD_Signal'] = signal
        df['MACD_Histogram'] = histogram

        # Bollinger Bands
        middle, upper, lower = self.gpu_indicators.bollinger_bands(
            close,
            self.config.indicator_params['BB']['period'],
            self.config.indicator_params['BB']['std']
        )
        df['BB_Middle'] = middle
        df['BB_Upper'] = upper
        df['BB_Lower'] = lower

        # ATR
        df['ATR'] = self.gpu_indicators.atr(
            high, low, close,
            self.config.indicator_params['ATR']['period']
        )

        # Volume indicators
        df['Volume_SMA'] = self.gpu_indicators.sma(volume, 20)

        # Price change
        df['Price_Change'] = df['Close'].pct_change()
        df['Volume_Change'] = df['Volume'].pct_change()

        return df

    def generate_chart_image(self, df: pd.DataFrame,
                            width: int = None,
                            height: int = None) -> np.ndarray:
        """Generate chart image from dataframe"""
        if width is None:
            width = self.config.chart_width
        if height is None:
            height = self.config.chart_height

        # Create a simple candlestick chart representation
        # This is a simplified version - you might want to use mplfinance for better charts
        image = np.zeros((height, width, 3), dtype=np.uint8)

        if len(df) == 0:
            return image

        # Normalize prices to fit in image
        prices = df[['Open', 'High', 'Low', 'Close']].values
        min_price = prices.min()
        max_price = prices.max()

        if max_price > min_price:
            normalized_prices = (prices - min_price) / (max_price - min_price)
            normalized_prices = normalized_prices * (height - 20) + 10

            # Draw candlesticks
            num_candles = min(len(df), width // 4)
            candle_width = width // num_candles

            for i in range(num_candles):
                idx = len(df) - num_candles + i
                x = i * candle_width + candle_width // 2

                open_y = int(height - normalized_prices[idx, 0])
                high_y = int(height - normalized_prices[idx, 1])
                low_y = int(height - normalized_prices[idx, 2])
                close_y = int(height - normalized_prices[idx, 3])

                # Determine color
                if df.iloc[idx]['Close'] > df.iloc[idx]['Open']:
                    color = (0, 255, 0)  # Green
                else:
                    color = (255, 0, 0)  # Red

                # Draw high-low line
                cv2.line(image, (x, high_y), (x, low_y), color, 1)

                # Draw open-close box
                top = min(open_y, close_y)
                bottom = max(open_y, close_y)
                left = x - candle_width // 4
                right = x + candle_width // 4

                cv2.rectangle(image, (left, top), (right, bottom), color, -1)

        return image

    def preprocess_image(self, image: np.ndarray,
                        normalize: bool = None) -> torch.Tensor:
        """Preprocess image for model input"""
        if normalize is None:
            normalize = self.config.normalize

        # Convert to tensor
        if isinstance(image, np.ndarray):
            tensor = torch.from_numpy(image).float()
        else:
            tensor = image.float()

        # Rearrange dimensions if needed (HWC -> CHW)
        if tensor.dim() == 3 and tensor.shape[-1] == 3:
            tensor = tensor.permute(2, 0, 1)

        # Normalize
        if normalize:
            tensor = tensor / 255.0
            # ImageNet normalization
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            tensor = (tensor - mean) / std

        return tensor

    def augment_image(self, image: torch.Tensor) -> torch.Tensor:
        """Apply data augmentation to chart image"""
        if not self.config.augment or np.random.random() > self.config.augmentation_prob:
            return image

        # Random horizontal flip (time reversal)
        if np.random.random() > 0.5:
            image = torch.flip(image, dims=[-1])

        # Random brightness adjustment
        if np.random.random() > 0.5:
            brightness = 0.8 + np.random.random() * 0.4
            image = image * brightness

        # Random noise
        if np.random.random() > 0.5:
            noise = torch.randn_like(image) * 0.01
            image = image + noise

        return torch.clamp(image, 0, 1)

    def create_dataset(self, symbols: List[str] = None,
                      timeframes: List[str] = None) -> Dict[str, torch.Tensor]:
        """Create dataset for multiple symbols and timeframes"""
        if symbols is None:
            symbols = self.config.symbols
        if timeframes is None:
            timeframes = self.config.timeframes

        dataset = {}

        # Map timeframes to yfinance intervals
        interval_map = {
            '1h': '1h',
            '1d': '1d',
            '1w': '1wk',
            '1m': '1mo'
        }

        for symbol in symbols:
            symbol_data = {}

            for timeframe in timeframes:
                interval = interval_map.get(timeframe, '1d')

                # Fetch data
                df = self.fetch_data(symbol, period='1y', interval=interval)

                if df is not None and not df.empty:
                    # Calculate indicators
                    df = self.calculate_indicators(df)

                    # Generate chart
                    chart_image = self.generate_chart_image(df)

                    # Preprocess
                    chart_tensor = self.preprocess_image(chart_image)

                    # Augment if in training mode
                    chart_tensor = self.augment_image(chart_tensor)

                    symbol_data[timeframe] = {
                        'image': chart_tensor,
                        'data': df,
                        'indicators': df[['RSI', 'MACD', 'ATR']].iloc[-1].to_dict()
                    }

            dataset[symbol] = symbol_data

        return dataset

    def batch_generator(self, dataset: Dict[str, Any],
                       batch_size: int = 32,
                       shuffle: bool = True) -> torch.Tensor:
        """Generate batches from dataset"""
        # Collect all images
        images = []
        labels = []

        for symbol, symbol_data in dataset.items():
            for timeframe, data in symbol_data.items():
                if 'image' in data:
                    images.append(data['image'])
                    # You can add labels here if needed

        if not images:
            return

        # Convert to tensor
        images = torch.stack(images)

        # Create indices
        n_samples = len(images)
        indices = np.arange(n_samples)

        if shuffle:
            np.random.shuffle(indices)

        # Generate batches
        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_indices = indices[start_idx:end_idx]

            batch_images = images[batch_indices]

            if self.config.pin_memory and torch.cuda.is_available():
                batch_images = batch_images.pin_memory()

            yield batch_images

    def save_cache(self, key: str, data: Any) -> None:
        """Save data to cache"""
        if self.config.enable_cache:
            cache_file = os.path.join(self.config.cache_dir, f"{key}.pt")
            torch.save(data, cache_file)

    def load_cache(self, key: str) -> Optional[Any]:
        """Load data from cache"""
        if self.config.enable_cache:
            cache_file = os.path.join(self.config.cache_dir, f"{key}.pt")
            if os.path.exists(cache_file):
                return torch.load(cache_file)
        return None


def create_data_processor(config: Optional[DataConfig] = None) -> FinancialDataProcessor:
    """Factory function to create data processor"""
    return FinancialDataProcessor(config)


if __name__ == "__main__":
    print("Testing Financial Data Processor...")

    # Create processor
    config = DataConfig()
    processor = create_data_processor(config)

    # Test data fetching
    print("\nFetching data for NVDA...")
    df = processor.fetch_data('NVDA', period='1m', interval='1d')

    if df is not None:
        print(f"Data shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")

        # Calculate indicators
        print("\nCalculating indicators...")
        df = processor.calculate_indicators(df)
        print(f"Indicators calculated. New columns: {len(df.columns)}")

        # Generate chart
        print("\nGenerating chart image...")
        chart = processor.generate_chart_image(df)
        print(f"Chart shape: {chart.shape}")

        # Preprocess image
        tensor = processor.preprocess_image(chart)
        print(f"Tensor shape: {tensor.shape}")

    # Test dataset creation
    print("\nCreating dataset for multiple symbols...")
    dataset = processor.create_dataset(symbols=['AAPL', 'NVDA'], timeframes=['1d'])
    print(f"Dataset symbols: {list(dataset.keys())}")

    # Test batch generation
    print("\nGenerating batches...")
    for i, batch in enumerate(processor.batch_generator(dataset, batch_size=2)):
        print(f"Batch {i}: {batch.shape}")
        if i >= 2:  # Just show first 3 batches
            break

    print("\n✅ Data processor test completed successfully!")