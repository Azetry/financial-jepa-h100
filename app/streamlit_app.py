"""
Streamlit Web Interface for Financial JEPA on H100
Author: Claude Code Assistant
Date: 2025-10-29
"""

import streamlit as st
import torch
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import time
from datetime import datetime, timedelta
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.engine import OptimizedInferenceEngine, InferenceConfig
from src.utils.gpu_monitor import H100Monitor
from src.data.data_processor import FinancialDataProcessor, DataConfig
from src.data.chart_generator import FinancialChartGenerator, ChartConfig

# Page configuration
st.set_page_config(
    page_title="Financial JEPA H100",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        background-color: rgba(28, 131, 225, 0.1);
        border: 1px solid #1c83e1;
    }
    h1 {
        color: #1c83e1;
    }
    .gpu-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'engine' not in st.session_state:
    with st.spinner("Loading models... This may take a moment."):
        config = InferenceConfig(
            batch_size=16,
            use_cuda_graphs=True,
            num_workers=2
        )
        st.session_state.engine = OptimizedInferenceEngine(config)
        st.session_state.engine.load_models()

if 'gpu_monitor' not in st.session_state:
    st.session_state.gpu_monitor = H100Monitor()

if 'data_processor' not in st.session_state:
    st.session_state.data_processor = FinancialDataProcessor(DataConfig())

if 'chart_generator' not in st.session_state:
    st.session_state.chart_generator = FinancialChartGenerator(ChartConfig())

# Title and description
st.title("🚀 Financial JEPA Analysis on NVIDIA H100")
st.markdown("**Real-time pattern recognition and analysis using I-JEPA with H100 optimization**")

# Sidebar
with st.sidebar:
    st.header("Configuration")

    # Symbol input
    symbol = st.text_input("Stock Symbol", value="NVDA").upper()

    # Timeframe selection
    timeframe = st.selectbox(
        "Timeframe",
        ["1d", "1h", "1w", "1m"],
        index=0
    )

    # Analysis options
    st.subheader("Analysis Options")
    show_patterns = st.checkbox("Show Pattern Detection", value=True)
    show_indicators = st.checkbox("Show Technical Indicators", value=True)
    show_anomalies = st.checkbox("Anomaly Detection", value=False)
    use_multi_timeframe = st.checkbox("Multi-Timeframe Analysis", value=False)

    # Performance options
    st.subheader("Performance Settings")
    use_fp8 = st.checkbox("Use FP8 Precision", value=True)
    use_cuda_graphs = st.checkbox("Use CUDA Graphs", value=True)
    batch_size = st.slider("Batch Size", 1, 64, 16)

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    # Chart display
    st.subheader(f"📊 {symbol} Chart Analysis")

    # Fetch and display data
    with st.spinner(f"Fetching data for {symbol}..."):
        # Map timeframe to yfinance interval
        interval_map = {"1h": "1h", "1d": "1d", "1w": "1wk", "1m": "1mo"}
        interval = interval_map.get(timeframe, "1d")

        df = st.session_state.data_processor.fetch_data(
            symbol,
            period="6mo" if timeframe in ["1h", "1d"] else "2y",
            interval=interval
        )

    if df is not None and not df.empty:
        # Calculate indicators
        df = st.session_state.data_processor.calculate_indicators(df)

        # Create Plotly chart
        fig = go.Figure()

        # Candlestick
        fig.add_trace(go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price'
        ))

        # Add indicators if selected
        if show_indicators:
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df['SMA_20'],
                mode='lines',
                name='SMA 20',
                line=dict(color='orange', width=1)
            ))
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df['SMA_50'],
                mode='lines',
                name='SMA 50',
                line=dict(color='blue', width=1)
            ))

        fig.update_layout(
            template='plotly_dark',
            height=500,
            xaxis_rangeslider_visible=False,
            yaxis_title='Price',
            xaxis_title='Date'
        )

        st.plotly_chart(fig, use_container_width=True)

        # Volume chart
        volume_fig = go.Figure()
        volume_fig.add_trace(go.Bar(
            x=df.index,
            y=df['Volume'],
            name='Volume',
            marker_color=np.where(df['Close'] > df['Open'], 'green', 'red')
        ))
        volume_fig.update_layout(
            template='plotly_dark',
            height=150,
            showlegend=False,
            yaxis_title='Volume',
            margin=dict(t=0)
        )
        st.plotly_chart(volume_fig, use_container_width=True)

        # Pattern Detection
        if show_patterns:
            st.subheader("🔍 Pattern Detection")

            with st.spinner("Analyzing patterns..."):
                # Generate chart image
                chart_image = st.session_state.chart_generator.generate(df)

                # Preprocess image
                if isinstance(chart_image, np.ndarray):
                    chart_tensor = st.session_state.data_processor.preprocess_image(chart_image)
                else:
                    chart_tensor = chart_image

                # Run inference
                result = st.session_state.engine.infer(chart_tensor, symbol)

            # Display detected patterns
            if result['patterns']:
                pattern_cols = st.columns(3)
                for i, (pattern, confidence) in enumerate(result['patterns'].items()):
                    col_idx = i % 3
                    with pattern_cols[col_idx]:
                        if confidence > 0.8:
                            st.success(f"**{pattern}**\n\nConfidence: {confidence:.1%}")
                        elif confidence > 0.6:
                            st.warning(f"**{pattern}**\n\nConfidence: {confidence:.1%}")
                        else:
                            st.info(f"**{pattern}**\n\nConfidence: {confidence:.1%}")
            else:
                st.info("No significant patterns detected")

        # Multi-timeframe analysis
        if use_multi_timeframe:
            st.subheader("📈 Multi-Timeframe Analysis")

            with st.spinner("Analyzing multiple timeframes..."):
                timeframes_to_analyze = ["1h", "1d", "1w", "1m"]
                analysis_results = st.session_state.engine.analyze_symbol(symbol, timeframes_to_analyze)

            # Display aggregated patterns
            if analysis_results['aggregated_patterns']:
                st.write("**Patterns consistent across timeframes:**")
                for pattern, confidence in analysis_results['aggregated_patterns'].items():
                    st.metric(pattern, f"{confidence:.1%}")

            # Recommendations
            if analysis_results['recommendations']:
                st.write("**Recommendations:**")
                for rec in analysis_results['recommendations']:
                    if "BULLISH" in rec:
                        st.success(rec)
                    elif "BEARISH" in rec:
                        st.error(rec)
                    else:
                        st.info(rec)

    else:
        st.error(f"Failed to fetch data for {symbol}")

with col2:
    # GPU Monitoring
    st.subheader("⚡ GPU Status")

    gpu_placeholder = st.empty()

    # Performance metrics
    st.subheader("📊 Performance Metrics")
    perf_placeholder = st.empty()

    # Model info
    st.subheader("🤖 Model Information")
    model_info = st.session_state.engine.jepa_model.get_model_info()
    st.json({
        'Model': model_info.get('model_name', 'I-JEPA'),
        'Parameters': f"{model_info.get('num_params', 0):.1f}M",
        'Device': model_info.get('device', 'CPU'),
        'Flash Attention': '✅' if model_info.get('flash_attention', False) else '❌',
        'FP8 Enabled': '✅' if model_info.get('fp8_enabled', False) else '❌',
        'CUDA Graphs': '✅' if model_info.get('cuda_graphs', False) else '❌'
    })

# Auto-refresh GPU monitoring
if st.checkbox("Auto-refresh GPU stats", value=True):
    refresh_interval = st.slider("Refresh interval (seconds)", 1, 10, 2)

    # Update GPU stats
    gpu_metrics = st.session_state.gpu_monitor.get_all_gpu_metrics()

    with gpu_placeholder.container():
        for metric in gpu_metrics:
            # GPU utilization gauge
            gpu_color = "green" if metric.gpu_utilization < 80 else "orange" if metric.gpu_utilization < 95 else "red"
            st.metric("GPU Utilization", f"{metric.gpu_utilization}%")

            # Memory usage
            mem_color = "green" if metric.memory_percent < 80 else "orange" if metric.memory_percent < 95 else "red"
            st.metric("Memory", f"{metric.memory_used_gb:.1f}/{metric.memory_total_gb:.1f} GB")

            # Temperature
            temp_color = "green" if metric.temperature < 70 else "orange" if metric.temperature < 80 else "red"
            st.metric("Temperature", f"{metric.temperature}°C")

            # Power
            st.metric("Power", f"{metric.power_draw:.0f}W")

    # Update performance metrics
    with perf_placeholder.container():
        stats = st.session_state.engine.get_stats()
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Requests", stats['total_requests'])
            st.metric("Workers", stats['workers'])
        with col2:
            st.metric("Avg Latency", f"{stats.get('avg_latency_ms', 0):.1f} ms")
            st.metric("Throughput", f"{stats.get('avg_throughput', 0):.1f} img/s")

    # Auto refresh
    time.sleep(refresh_interval)
    st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Financial JEPA on NVIDIA H100 | Built with PyTorch and CUDA 12.0+</p>
    <p>Optimized for H100: FP8, Flash Attention 2, CUDA Graphs</p>
</div>
""", unsafe_allow_html=True)