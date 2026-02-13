@echo off
echo Setting up Virtual Cell Challenge Environment...

echo Creating conda environment 'virtual_cell'...
call conda create -n virtual_cell python=3.10 -y
call conda activate virtual_cell

echo Installing PyTorch with CUDA support...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo Installing core dependencies from requirements.txt...
pip install -r requirements.txt

echo Installing specialized packages...
REM Note: Some packages might need manual installation or specific versions
REM e.g., torch-geometric often needs specific wheels matching torch/cuda versions
pip install torch-geometric

echo Environment setup complete!
echo To activate: conda activate virtual_cell
pause
