# CUDA 12.3
# Python 3.11.8

pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Install PyG dependencies
pip install pyg_lib -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
pip install torch_scatter -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
pip install torch_sparse -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
pip install torch_cluster -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
pip install torch_spline_conv -f https://data.pyg.org/whl/torch-2.6.0+cu124.html

pip install torch_geometric -f https://data.pyg.org/whl/torch-2.6.0+cu124.html

# Install the rest of the packages
echo ""
echo "=================================================="
echo "Install the rest of the packages in requirements.txt via [pip install -r requirements.txt]"
echo "=================================================="
echo ""
pip install -r requirements.txt
pip install scipy==1.12.0

pip install Cython==3.2.4
pip install --no-build-isolation ./sparsesvd-0.2.2