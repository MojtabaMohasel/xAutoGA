#!/bin/bash
ENV_NAME="xAutoGA"

# 1. Force Matplotlib to use a temp directory (fixes the "Home Directory" crash on Linux too)
export MPLCONFIGDIR="/tmp/matplotlib_cache_$(whoami)"
mkdir -p $MPLCONFIGDIR

# 2. Better Conda Hook (Checks more locations)
CONDA_SH_PATHS=(
    "$HOME/anaconda3/etc/profile.d/conda.sh"
    "$HOME/miniconda3/etc/profile.d/conda.sh"
    "/opt/anaconda3/etc/profile.d/conda.sh"
    "/opt/miniconda3/etc/profile.d/conda.sh"
)

for path in "${CONDA_SH_PATHS[@]}"; do
    if [ -f "$path" ]; then
        source "$path"
        break
    fi
done

# 3. Activate and Install if missing
conda activate $ENV_NAME
if [ $? -ne 0 ]; then
    echo "Environment $ENV_NAME not found. Installing..."
    conda env create -f environment.yml
    
    # Re-activate after creation to ensure pip installs into the RIGHT place
    conda activate $ENV_NAME
    
    # Stage 2: Force the "Conflict" packages in specifically
    pip install "tensorflow==2.18.*"
    pip install "numpy==2.2.6" "ruleopt==1.1.4" "ortools==9.11.4210" "rulekit==2.1.24.2" "openai==2.6.1"
fi

echo "Starting Application..."
# Check GPU
python -c "import tensorflow as tf; print('Num GPUs Available: ', len(tf.config.list_physical_devices('GPU')))"

# 4. Launch (using the absolute path to stay safe)
python gui.py
