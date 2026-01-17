# Quick Setup Guide

## For Local Testing (Windows/Mac/Linux)

### 1. Setup Environment

```bash
# Create virtual environment (optional but recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Test with Mock Data

```bash
# Run a quick test with synthetic data (no real dataset needed)
python train.py --use-mock-data
```

This will:
- Generate 2000 mock training samples
- Generate 1000 mock test samples
- Train the complete pipeline
- Save results to `results/` and `logs/`

Expected output:
```
Loading configuration...
Starting Hybrid Cascade QSVM Training Pipeline
...
STEP 1: DATA LOADING
Using MOCK DATA for testing...
...
Accuracy: ~0.94
Cascade Efficiency: ~85%
```

### 3. Customize Configuration

Edit `config.yaml` to change:

```yaml
data:
  use_mock_data: true
  mock_train_samples: 2000  # Increase for more data
  mock_test_samples: 1000

classical:
  uncertainty_threshold: 0.85  # Lower = more quantum samples

quantum:
  use_quantum: true  # Set to false for classical-only
```

### 4. Run without Quantum (Faster)

```bash
# Use classical SVM for hard samples (no quantum computation)
python train.py --use-mock-data --no-quantum
```

## For Google Colab

### 1. Upload to Google Drive

Upload the entire `QUANTUM SVM` folder to your Google Drive.

### 2. Open Colab Notebook

Create a new notebook with:

```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Navigate to project
import os
os.chdir('/content/drive/MyDrive/QUANTUM SVM')

# Install dependencies
!pip install -r requirements.txt

# Run training
!python train.py --use-mock-data
```

### 3. With Real Dataset

```python
# The script will automatically download NSL-KDD
!python train.py
```

## For Real NSL-KDD Dataset

### Option 1: Automatic Download

```bash
# Script will auto-download if files not found
python train.py
```

### Option 2: Manual Download

1. Download from: https://www.unb.ca/cic/datasets/nsl.html
2. Extract `KDDTrain+.txt` and `KDDTest+.txt`
3. Place in `data/raw/` folder
4. Run: `python train.py`

## Project Structure After First Run

```
QUANTUM SVM/
├── data/
│   ├── raw/
│   │   ├── KDDTrain+_mock.txt     # Generated mock data
│   │   └── KDDTest+_mock.txt
│   └── processed/
│       ├── X_train_pca.npy        # Processed features
│       ├── X_test_pca.npy
│       ├── y_train.npy
│       └── y_test.npy
│
├── models/
│   └── hybrid_cascade_v3_YYYYMMDD_HHMMSS/
│       ├── cascade_filter.pkl     # Random Forest
│       ├── autoencoder.pth        # PyTorch model
│       ├── qsvm.pkl               # Quantum SVM
│       └── metadata.pkl
│
├── logs/
│   ├── hybrid_cascade_v3_YYYYMMDD_HHMMSS.log
│   └── hybrid_cascade_v3_metrics_YYYYMMDD_HHMMSS.json
│
├── results/
│   └── hybrid_cascade_v3_YYYYMMDD_HHMMSS_results.txt
│
└── cache/
    └── kernels/                    # Cached quantum kernels
```

## Common Commands

```bash
# Basic training with mock data
python train.py --use-mock-data

# Training with real dataset
python train.py

# Classical-only (no quantum)
python train.py --no-quantum

# Custom experiment name
python train.py --name my_experiment

# Specify different config
python train.py --config custom_config.yaml
```

## Troubleshooting

### Issue: ModuleNotFoundError
```bash
# Make sure you're in the project directory
cd "QUANTUM SVM"
pip install -r requirements.txt
```

### Issue: Qiskit not found
```bash
# Install quantum dependencies
pip install qiskit qiskit-machine-learning qiskit-aer
```

### Issue: Out of memory
Edit `config.yaml`:
```yaml
data:
  mock_train_samples: 500  # Reduce sample size
  mock_test_samples: 250

autoencoder:
  batch_size: 32           # Reduce batch size
```

### Issue: CUDA error
Use CPU instead:
```yaml
autoencoder:
  device: "cpu"
```

## Next Steps

1. ✅ Run with mock data to verify installation
2. ✅ Review logs in `logs/` folder
3. ✅ Check results in `results/` folder
4. ✅ Experiment with different configurations
5. ✅ Train with real NSL-KDD dataset
6. ✅ Analyze cascade efficiency metrics

## Performance Expectations

| Configuration | Training Time | Accuracy | Cascade Efficiency |
|--------------|---------------|----------|-------------------|
| Mock (1000 samples, no quantum) | ~30s | ~90% | 85-90% |
| Mock (1000 samples, with quantum) | ~2-3 min | ~92% | 85-90% |
| NSL-KDD (full, no quantum) | ~3-5 min | ~93% | 85-90% |
| NSL-KDD (full, with quantum) | ~10-15 min | ~94% | 85-90% |

*Times are approximate and depend on hardware*

## Questions?

Check the main `README.md` for detailed documentation or review the code comments in `src/` modules.
