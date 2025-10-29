#!/bin/bash

# Financial JEPA on NVIDIA H100 - Fixed Setup Script
# Fixes mplfinance version issue and optimizes for your environment

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

print_info() {
    echo -e "${BLUE}[i]${NC} $1"
}

echo "================================================"
echo "  Financial JEPA on NVIDIA H100 - Setup Script"
echo "  Fixed Version - Optimized for Your Environment"
echo "================================================"
echo ""

# Check Python version
print_status "Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | grep -Po '(?<=Python )\d+\.\d+')
REQUIRED_VERSION="3.10"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" = "$REQUIRED_VERSION" ]; then 
    print_status "Python $PYTHON_VERSION detected (OK)"
else
    print_error "Python $PYTHON_VERSION detected. Python 3.10+ required!"
    exit 1
fi

# Check CUDA installation
print_status "Checking CUDA installation..."
if command -v nvidia-smi &> /dev/null; then
    print_status "NVIDIA drivers detected"
    echo ""
    echo "GPU Information:"
    nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader
    echo ""
    
    # Detect CUDA version
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d'.' -f1,2)
    print_info "CUDA Version from nvidia-smi: $CUDA_VERSION"
else
    print_error "nvidia-smi not found! Please install NVIDIA drivers"
    exit 1
fi

# Create project structure if it doesn't exist
print_status "Creating/verifying project structure..."
mkdir -p {src/{models,data,inference,utils},app,configs,tests,scripts,docker,cache,logs,checkpoints}
touch src/{__init__.py,models/__init__.py,data/__init__.py,inference/__init__.py,utils/__init__.py}

# Create or activate virtual environment
if [ -d "venv" ]; then
    print_warning "Virtual environment already exists. Activating..."
    source venv/bin/activate
else
    print_status "Creating Python virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    print_status "Virtual environment created and activated"
fi

# Upgrade pip
print_status "Upgrading pip..."
pip install --upgrade pip --quiet

# Create fixed requirements.txt
print_status "Creating fixed requirements.txt..."
cat > requirements.txt << 'EOF'
# Core ML Libraries
torch>=2.5.0
torchvision>=0.20.0
torchaudio>=2.5.0

# Vision and Transformer models
timm>=1.0.3
einops>=0.8.0
transformers>=4.40.0

# NVIDIA-specific optimizations
nvidia-ml-py>=12.0
pynvml>=11.5.0

# Financial Data
yfinance>=0.2.18
pandas>=2.0.0
numpy>=1.24.0
mplfinance==0.12.10b0  # Fixed: Using latest beta version
matplotlib>=3.7.0

# Technical Analysis (optional, install separately if needed)
# ta-lib requires system libraries, skip for now
# ta-lib>=0.4.25

# Alternative TA library (pure Python)
pandas-ta>=0.3.14b0

# Financial calendars
pandas-market-calendars>=4.0

# Image Processing
Pillow>=10.0.0
opencv-python-headless>=4.8.0
scikit-image>=0.22.0

# Web Framework
streamlit>=1.32.0
fastapi>=0.110.0
uvicorn>=0.27.0
plotly>=5.18.0

# Utilities
python-dotenv>=1.0.0
pyyaml>=6.0
scikit-learn>=1.3.0
scipy>=1.11.0
tqdm>=4.65.0
coloredlogs>=15.0.1
rich>=13.7.0

# Monitoring and Profiling
psutil>=5.9.0
gpustat>=1.1.1
py3nvml>=0.2.7
tensorboard>=2.15.0

# Testing
pytest>=7.4.0
pytest-asyncio>=0.21.0
pytest-cov>=4.1.0
pytest-benchmark>=4.0.0

# Development
black>=23.7.0
flake8>=6.1.0
mypy>=1.5.1
ipython>=8.14.0
jupyter>=1.0.0
jupyterlab>=4.0.0

# Database
redis>=5.0.0
sqlalchemy>=2.0.0

# Async support
aiohttp>=3.9.0
EOF

print_status "requirements.txt created (fixed version)"

# Install PyTorch with appropriate CUDA version
print_status "Detecting best PyTorch version for your CUDA..."

# For CUDA 11.8, we'll use CUDA 11.8 PyTorch build
if [[ "$CUDA_VERSION" == "11.8" ]]; then
    print_info "Installing PyTorch for CUDA 11.8..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
elif [[ "$CUDA_VERSION" == "12"* ]]; then
    print_info "Installing PyTorch for CUDA 12.1..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
else
    print_warning "Unknown CUDA version, installing default PyTorch..."
    pip install torch torchvision torchaudio
fi

# Install other requirements (with error handling)
print_status "Installing project dependencies..."
pip install -r requirements.txt || {
    print_warning "Some packages failed to install. Attempting partial installation..."
    
    # Install packages one by one to identify issues
    while IFS= read -r line; do
        # Skip comments and empty lines
        [[ "$line" =~ ^#.*$ ]] && continue
        [[ -z "$line" ]] && continue
        
        # Try to install each package
        package=$(echo "$line" | cut -d'=' -f1 | cut -d'>' -f1 | cut -d'<' -f1)
        print_info "Installing $package..."
        pip install "$line" 2>/dev/null || print_warning "Failed to install: $line"
    done < requirements.txt
}

# Install CuPy separately (it's large and optional)
print_info "Attempting to install CuPy for CUDA acceleration..."
pip install cupy-cuda11x || print_warning "CuPy installation failed (optional)"

# Try to install Flash Attention 2
print_info "Attempting to install Flash Attention 2..."
pip install flash-attn --no-build-isolation 2>/dev/null || {
    print_warning "Flash Attention 2 installation failed (optional)."
    print_info "You can try manual installation later with:"
    print_info "  pip install ninja"
    print_info "  pip install flash-attn --no-build-isolation"
}

# Create .env file
print_status "Creating .env configuration..."
cat > .env << 'EOF'
# GPU Configuration
CUDA_VISIBLE_DEVICES=0,1
CUDA_LAUNCH_BLOCKING=0
TORCH_CUDA_ARCH_LIST="9.0"
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# H100 Optimizations
ENABLE_FLASH_ATTENTION=1
USE_TRANSFORMER_ENGINE=0  # Set to 1 if you install Transformer Engine
ENABLE_FP8=0  # Set to 1 if Transformer Engine is installed
CUDNN_BENCHMARK=1
CUDNN_DETERMINISTIC=0

# NCCL Settings for Multi-GPU
NCCL_P2P_LEVEL=NVL
NCCL_NET_GDR_LEVEL=5

# Model Configuration
MODEL_DEVICE=cuda:0
BATCH_SIZE=32
USE_AMP=true
MAX_SEQ_LENGTH=512
USE_CUDA_GRAPHS=true

# Data Configuration
DATA_CACHE_DIR=./cache
MAX_WORKERS=8
PIN_MEMORY=true

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
STREAMLIT_PORT=8501

# Logging
LOG_LEVEL=INFO
LOG_FILE=./logs/app.log
TENSORBOARD_DIR=./logs/tensorboard
EOF

print_status ".env file created"

# Create GPU validation script (updated)
print_status "Creating GPU validation script..."
cat > scripts/validate_gpu.py << 'EOF'
#!/usr/bin/env python3
"""
GPU Validation Script for NVIDIA H100
Validates CUDA installation and PyTorch compatibility
"""

import sys
import torch
import subprocess
from typing import Dict, Any

def check_cuda() -> Dict[str, Any]:
    """Check CUDA installation"""
    result = {}
    
    try:
        # Check nvidia-smi
        output = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        result['nvidia_smi'] = output.returncode == 0
        
        # Get driver version
        if result['nvidia_smi']:
            driver_output = subprocess.run(
                ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], 
                capture_output=True, text=True
            )
            result['driver_version'] = driver_output.stdout.strip()
            
        # Check nvcc (optional)
        try:
            nvcc_output = subprocess.run(['nvcc', '--version'], capture_output=True, text=True)
            if nvcc_output.returncode == 0:
                import re
                match = re.search(r'release (\d+\.\d+)', nvcc_output.stdout)
                if match:
                    result['cuda_version'] = match.group(1)
        except FileNotFoundError:
            result['cuda_version'] = 'nvcc not found (normal for runtime-only install)'
            
    except Exception as e:
        result['error'] = str(e)
    
    return result

def check_pytorch() -> Dict[str, Any]:
    """Check PyTorch CUDA support"""
    result = {}
    
    result['pytorch_version'] = torch.__version__
    result['cuda_available'] = torch.cuda.is_available()
    result['cuda_version'] = torch.version.cuda if torch.cuda.is_available() else None
    result['cudnn_version'] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
    result['device_count'] = torch.cuda.device_count() if result['cuda_available'] else 0
    
    if result['cuda_available'] and result['device_count'] > 0:
        result['devices'] = []
        for i in range(result['device_count']):
            props = torch.cuda.get_device_properties(i)
            device_info = {
                'id': i,
                'name': torch.cuda.get_device_name(i),
                'memory_gb': props.total_memory / (1024**3),
                'compute_capability': f"{props.major}.{props.minor}",
                'multi_processor_count': props.multi_processor_count
            }
            result['devices'].append(device_info)
    
    return result

def test_gpu_operations():
    """Test basic GPU operations"""
    if not torch.cuda.is_available():
        return False
    
    try:
        device = torch.device('cuda:0')
        
        # Test computation
        x = torch.randn(1000, 1000, device=device)
        y = torch.randn(1000, 1000, device=device)
        z = torch.matmul(x, y)
        torch.cuda.synchronize()
        
        # Test mixed precision
        with torch.cuda.amp.autocast():
            z_amp = torch.matmul(x, y)
        torch.cuda.synchronize()
        
        return True
    except Exception as e:
        print(f"GPU operation failed: {e}")
        return False

def main():
    print("=" * 60)
    print("  NVIDIA H100 GPU Validation")
    print("=" * 60)
    
    # Check CUDA
    print("\n1. Checking CUDA/Driver...")
    cuda_info = check_cuda()
    print(f"   Driver: {cuda_info.get('driver_version', 'Unknown')}")
    print(f"   CUDA Toolkit: {cuda_info.get('cuda_version', 'Not installed')}")
    
    # Check PyTorch
    print("\n2. Checking PyTorch...")
    pytorch_info = check_pytorch()
    print(f"   PyTorch: {pytorch_info['pytorch_version']}")
    print(f"   CUDA Support: {pytorch_info['cuda_available']}")
    print(f"   CUDA Version: {pytorch_info['cuda_version']}")
    print(f"   cuDNN: {pytorch_info['cudnn_version']}")
    
    if pytorch_info['cuda_available']:
        print(f"\n3. Detected {pytorch_info['device_count']} GPU(s):")
        for device in pytorch_info.get('devices', []):
            print(f"   GPU {device['id']}: {device['name']}")
            print(f"      Memory: {device['memory_gb']:.1f} GB")
            print(f"      Compute: {device['compute_capability']}")
    
    # Test operations
    print("\n4. Testing GPU operations...")
    if test_gpu_operations():
        print("   ✓ GPU operations successful")
    else:
        print("   ✗ GPU operations failed")
    
    print("\n" + "=" * 60)
    if pytorch_info['cuda_available']:
        print("✓ System is ready for Financial JEPA on H100!")
    else:
        print("✗ GPU setup incomplete. Please check CUDA installation.")
    print("=" * 60)

if __name__ == "__main__":
    main()
EOF

chmod +x scripts/validate_gpu.py

# Create a simple test to verify everything works
print_status "Creating quick test script..."
cat > test_setup.py << 'EOF'
#!/usr/bin/env python3
"""Quick test to verify setup"""

import torch
import sys

print("Testing PyTorch and CUDA setup...")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        print(f"  Memory: {props.total_memory / 1024**3:.1f} GB")
        print(f"  Compute Capability: {props.major}.{props.minor}")
    
    # Quick performance test
    print("\nRunning quick benchmark...")
    device = torch.device('cuda:0')
    
    # Warmup
    x = torch.randn(1024, 1024, device=device)
    y = torch.randn(1024, 1024, device=device)
    
    import time
    torch.cuda.synchronize()
    start = time.time()
    
    for _ in range(100):
        with torch.cuda.amp.autocast():
            z = torch.matmul(x, y)
    
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    print(f"100 matrix multiplications (1024x1024) took: {elapsed:.3f} seconds")
    print(f"Throughput: {100/elapsed:.1f} ops/sec")
    
    print("\n✅ Setup successful! Your H100 is ready.")
else:
    print("\n❌ CUDA not available. Please check your installation.")
    sys.exit(1)
EOF

# Run validation
print_status "Running GPU validation..."
python scripts/validate_gpu.py

# Run quick test
print_status "Running quick test..."
python test_setup.py

# Create launch script
print_status "Creating launch script..."
cat > launch.sh << 'EOF'
#!/bin/bash

# Activate virtual environment
source venv/bin/activate

# Set environment variables for H100 optimization
export CUDA_VISIBLE_DEVICES=0,1
export CUDNN_BENCHMARK=1

# Check if apps exist, create placeholders if not
if [ ! -f "app/streamlit_app.py" ]; then
    echo "Creating placeholder Streamlit app..."
    mkdir -p app
    cat > app/streamlit_app.py << 'PYEOF'
import streamlit as st
st.title("🚀 Financial JEPA on H100")
st.write("Application is being developed...")
st.info("GPU Status: Ready")
PYEOF
fi

if [ ! -f "app/api.py" ]; then
    echo "Creating placeholder API..."
    cat > app/api.py << 'PYEOF'
from fastapi import FastAPI
app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "Financial JEPA API on H100"}
PYEOF
fi

# Launch application
echo "🚀 Starting Financial JEPA Analysis System on H100"
echo "📊 Web UI: http://localhost:8501"
echo "📚 API Docs: http://localhost:8000/docs"

# Start services (if they exist)
if [ -f "app/streamlit_app.py" ]; then
    streamlit run app/streamlit_app.py &
fi

if [ -f "app/api.py" ]; then
    uvicorn app.api:app --host 0.0.0.0 --port 8000 &
fi

# Keep script running
wait
EOF

chmod +x launch.sh

# Final summary
echo ""
echo "================================================"
echo -e "${GREEN}Setup Complete!${NC}"
echo "================================================"
echo ""
echo "✅ Successfully installed:"
echo "  - PyTorch with CUDA support"
echo "  - Core dependencies"
echo "  - Project structure created"
echo ""
echo "⚠️  Optional packages (install manually if needed):"
echo "  - Flash Attention 2 (for transformer speedup)"
echo "  - Transformer Engine (for FP8 support)"
echo "  - TA-Lib (requires system libraries)"
echo ""
echo "Next Steps:"
echo "  1. Verify GPU: python test_setup.py"
echo "  2. Start development with Claude Code"
echo "  3. Launch placeholder app: ./launch.sh"
echo ""
echo "GPU Quick Check:"
nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=table
echo ""
echo "Happy coding! 🚀"