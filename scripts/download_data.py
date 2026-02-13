
# scripts/download_data.py

import os
import requests
import scanpy as sc
import anndata as ad
from tqdm import tqdm

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
EXTERNAL_DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'external')

def download_file(url, target_path):
    """
    Download a file from a URL to a local path with progress bar.
    """
    if os.path.exists(target_path):
        print(f"File already exists: {target_path}")
        return

    print(f"Downloading {url} to {target_path}...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024 # 1 Kibibyte
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(target_path), exist_ok=True)

    with open(target_path, 'wb') as file, tqdm(
        desc=target_path,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(block_size):
            size = file.write(data)
            bar.update(size)

def main():
    # Ensure directories exist
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(EXTERNAL_DATA_DIR, exist_ok=True)

    # 1. Download H1 hESC Challenge Data
    # Note: These are placeholder URLs. In a real scenario, you would use the official challenge links.
    # Refer to virtualcellchallenge.org for actual links if available.
    VCC_BASE_URL = "https://virtualcellchallenge.org/data" # Placeholder
    
    # download_file(f"{VCC_BASE_URL}/train.h5ad", os.path.join(DATA_DIR, 'train.h5ad'))
    # download_file(f"{VCC_BASE_URL}/val.h5ad", os.path.join(DATA_DIR, 'val.h5ad'))
    # download_file(f"{VCC_BASE_URL}/test.h5ad", os.path.join(DATA_DIR, 'test.h5ad'))
    
    print("\n[NOTE] Please replace placeholder URLs with actual Virtual Cell Challenge data links.")
    print("If data is not publicly accessible via direct link, place files manually in: data/raw/")

    # 2. Download External Datasets (for Transfer Learning - Winning Strategy)
    # Using CellxGene or similar public repositories
    
    # Example: Replogle 2022 (K562 CRISPRi)
    # This is a massive dataset, often available via cellxgene-census or direct download
    # Here we simulate with a placeholder or small sample if possible
    print("\n[TODO] Download Replogle 2022 (K562) dataset for transfer learning.")
    # download_file("https://.../replogle_2022.h5ad", os.path.join(EXTERNAL_DATA_DIR, 'replogle_2022.h5ad'))

    # 3. Load and Verify (if files exist)
    try:
        train_path = os.path.join(DATA_DIR, 'train.h5ad')
        if os.path.exists(train_path):
             adata = sc.read_h5ad(train_path)
             print(f"\nSuccessfully loaded train.h5ad: {adata}")
        else:
            print(f"\nTraining file not found at {train_path}. Please download manually.")
    except Exception as e:
        print(f"Error loading data: {e}")

if __name__ == '__main__':
    main()
