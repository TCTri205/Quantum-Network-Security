# Hybrid Quantum-Classical SVM for Network Intrusion Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This project implements a **Hybrid Cascade Architecture** that combines classical machine learning with quantum computing for network intrusion detection on the NSL-KDD dataset.

### Architecture

```
Input Data (NSL-KDD)
    ↓
Preprocessing (Feature Engineering, Encoding, Scaling, SelectKBest → 20 features)
    ↓
┌─────────────────────────────────────────────────────────┐
│  STAGE 1: Classical Filter (Random Forest)             │
│  • Filters ~80-90% "easy" samples (high confidence)     │
│  • Identifies ~10-20% "hard" samples (low confidence)   │
└─────────────────────────────────────────────────────────┘
    ↓                                   ↓
Easy Samples                        Hard Samples
(Direct Classification)                 ↓
    ↓                    ┌──────────────────────────────┐
    ↓                    │  STAGE 2: Quantum Pipeline   │
    ↓                    │  • Autoencoder (20 → 4)      │
    ↓                    │  • Quantum Kernel (4 qubits) │
    ↓                    │  • QSVM Classification       │
    ↓                    └──────────────────────────────┘
    ↓                                   ↓
    └───────────────┬───────────────────┘
                    ↓
            Final Predictions
```

### Key Features

- **Hybrid Cascade Design**: Reduces quantum computational load by 80-90%
- **Supervised Autoencoder**: Non-linear dimensionality reduction (20 → 4 features)
- **Quantum Kernels**: ZZFeatureMap with kernel matrix caching
- **Comprehensive Logging**: Track cascade efficiency and performance metrics
- **Configurable**: YAML-based configuration for easy experimentation

## Installation

### Prerequisites

- Python 3.10 or higher
- For quantum features: Qiskit 1.0+

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd "QUANTUM SVM"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) For GPU support:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

### 1. Test with Mock Data (Local)

```bash
python train.py --config config.yaml --use-mock-data
```

This runs the complete pipeline with synthetic data for testing.

### 2. Download and Train with NSL-KDD

```bash
# The script will automatically download NSL-KDD if not found
python train.py --config config.yaml
```

### 3. Train without Quantum (Classical Baseline)

```bash
python train.py --config config.yaml --no-quantum
```

## Project Structure

```
QUANTUM SVM/
├── config.yaml              # Main configuration file
├── train.py                 # Main training script
├── requirements.txt         # Python dependencies
│
├── src/                     # Source code
│   ├── __init__.py
│   ├── data_loader.py       # NSL-KDD loading + mock data
│   ├── preprocessing.py     # Feature engineering & selection
│   ├── reduction.py         # Supervised Autoencoder
│   ├── classical.py         # Cascade Filter (Random Forest)
│   ├── quantum.py           # Quantum Kernel & QSVM
│   ├── classifier.py        # Hybrid Cascade orchestrator
│   └── logger.py            # Experiment logging
│
├── data/                    # Data directory
│   ├── raw/                 # NSL-KDD raw files
│   └── processed/           # Processed data
│
├── models/                  # Saved models
├── results/                 # Experiment results
├── logs/                    # Training logs
├── cache/                   # Kernel cache
│
└── docs/                    # Documentation
    ├── system_design.md     # System architecture (V3)
    ├── experiment_design.md # Experiment design
    ├── research_outline.md  # Research outline
    └── optimization_summary.md
```

## Configuration

Edit `config.yaml` to customize:

- **Data**: Mock data settings, file paths
- **Classical Filter**: Random Forest parameters, cascade threshold
- **Autoencoder**: Hidden layers, epochs, learning rate
- **Quantum**: Qubits, feature map, entanglement pattern
- **Experiment**: Metrics, logging, visualization

Example:
```yaml
classical:
  uncertainty_threshold: 0.85  # 85% easy samples
  n_estimators: 200
  max_depth: 20

autoencoder:
  latent_dim: 4
  hidden_dims: [16, 8]
  epochs: 50
  learning_rate: 0.001

quantum:
  n_qubits: 4
  feature_map: "zz"
  reps: 2
  entanglement: "full"
```

## Usage Examples

### Basic Training

```python
from src.data_loader import NSL_KDD_Loader
from src.preprocessing import NSL_KDD_Preprocessor
from src.classifier import HybridCascadeClassifier

# Load data
loader = NSL_KDD_Loader()
df_train, df_test = loader.load_data(use_mock=True)

# Preprocess
preprocessor = NSL_KDD_Preprocessor(selection_k=20)
X_train, X_test, y_train, y_test = preprocessor.process(df_train, df_test)

# Train
classifier = HybridCascadeClassifier(
    uncertainty_threshold=0.85,
    n_qubits=4,
    use_quantum=True
)
classifier.fit(X_train, y_train)

# Evaluate
results = classifier.evaluate(X_test, y_test)
print(f"Accuracy: {results['accuracy']:.4f}")
print(f"Cascade Efficiency: {results['cascade_efficiency']:.1f}%")
```

### Individual Components

```python
# Classical Filter only
from src.classical import CascadeFilter

filter = CascadeFilter(uncertainty_threshold=0.85)
filter.fit(X_train, y_train)
easy_samples, hard_samples = filter.filter_easy_hard(X_test, y_test)

# Autoencoder only
from src.reduction import SupervisedAutoencoder, SupervisedAutoencoderTrainer

model = SupervisedAutoencoder(input_dim=20, latent_dim=4)
trainer = SupervisedAutoencoderTrainer(model)
trainer.fit(X_train, y_train, X_val, y_val, epochs=50)

# Quantum Kernel only
from src.quantum import QuantumKernelBuilder, QuantumSVM

kernel_builder = QuantumKernelBuilder(n_qubits=4, feature_map='zz')
qsvm = QuantumSVM(kernel_builder, C=1.0)
qsvm.fit(X_train_latent, y_train)
```

## Results

Expected performance on NSL-KDD:

| Metric | Value |
|--------|-------|
| Accuracy | ~94% |
| F1-Score | ~93% |
| Cascade Efficiency | 85-90% |
| Training Time | ~3-5 min (mock data) |

## Running on Google Colab

1. Upload the project to Google Drive
2. Mount Drive in Colab:
```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/QUANTUM SVM
```

3. Install dependencies:
```bash
!pip install -r requirements.txt
```

4. Run training:
```bash
!python train.py --config config.yaml
```

## Troubleshooting

### Qiskit Import Error
If quantum features are not available:
```bash
pip install qiskit qiskit-machine-learning qiskit-aer
```

### CUDA/GPU Issues
For CPU-only mode, edit `config.yaml`:
```yaml
autoencoder:
  device: "cpu"
```

### Memory Issues
Reduce batch size or use smaller mock data:
```yaml
data:
  mock_train_samples: 1000
  mock_test_samples: 500

autoencoder:
  batch_size: 32
```

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{hybrid_qsvm_2024,
  title={Hybrid Quantum-Classical SVM for Network Intrusion Detection},
  author={NCKH Team},
  year={2024},
  publisher={GitHub}
}
```

## License

This project is licensed under the MIT License.

## Acknowledgments

- NSL-KDD Dataset: University of New Brunswick
- Qiskit: IBM Quantum
- System Design based on Cascade Architecture (V3)

## Contact

For questions or issues, please open an issue on GitHub.
