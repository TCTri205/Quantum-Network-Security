"""
Hybrid Quantum-Classical SVM for Network Intrusion Detection

This package implements a Hybrid Cascade Architecture combining:
- Classical Random Forest (Stage 1 Filter)
- Supervised Autoencoder (Dimensionality Reduction)
- Quantum SVM (Stage 2 for Hard Samples)

Modules:
    data_loader: NSL-KDD dataset loading and mock data generation
    preprocessing: Feature engineering, encoding, scaling, and selection
    reduction: Supervised Autoencoder for non-linear dimensionality reduction
    classical: Cascade Filter using Random Forest
    quantum: Quantum Kernel and QSVM implementation
    classifier: Hybrid Cascade Classifier orchestrator
    logger: Experiment logging and metrics tracking
"""

__version__ = "3.0.0"
__author__ = "NCKH Team"

from .data_loader import NSL_KDD_Loader
from .preprocessing import NSL_KDD_Preprocessor
from .reduction import SupervisedAutoencoder, SupervisedAutoencoderTrainer, LatentTransformer
from .classical import CascadeFilter, AdaptiveThresholdFilter
from .classifier import HybridCascadeClassifier
from .logger import ExperimentLogger, CascadeMetricsTracker

# Conditional import for quantum (may not be available in all environments)
try:
    from .quantum import QuantumKernelBuilder, QuantumSVM
    QUANTUM_AVAILABLE = True
except ImportError:
    QUANTUM_AVAILABLE = False
    print("Warning: Quantum modules not available. Install qiskit to enable quantum features.")

__all__ = [
    'NSL_KDD_Loader',
    'NSL_KDD_Preprocessor',
    'SupervisedAutoencoder',
    'SupervisedAutoencoderTrainer',
    'LatentTransformer',
    'CascadeFilter',
    'AdaptiveThresholdFilter',
    'HybridCascadeClassifier',
    'ExperimentLogger',
    'CascadeMetricsTracker',
]

if QUANTUM_AVAILABLE:
    __all__.extend(['QuantumKernelBuilder', 'QuantumSVM'])
