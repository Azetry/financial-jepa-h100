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
