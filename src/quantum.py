"""
Quantum Kernel Module for QSVM with Kernel Matrix Caching

This module implements Stage 2 of the Cascade system:
- Quantum Feature Maps (ZZFeatureMap) for encoding 4D latent features
- Quantum Kernel Alignment (QKA) for measuring kernel quality
- Kernel Matrix Caching to avoid redundant quantum circuit executions
- QSVM classifier using quantum kernels

Reference: System Design V3 - Hybrid Cascade Architecture
"""

import numpy as np
from typing import Optional, Tuple, Dict
import pickle
import os
import hashlib
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Qiskit imports
try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit_aer import AerSimulator
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False
    print("Warning: Qiskit not installed. Quantum features will not be available.")


class QuantumKernelBuilder:
    """
    Builds and manages quantum kernels for QSVM.
    
    Supports:
    - Multiple feature maps (ZZ, Pauli, custom)
    - Kernel matrix caching
    - Quantum Kernel Alignment metric
    """
    
    def __init__(
        self,
        n_qubits: int = 4,
        feature_map_type: str = 'zz',
        reps: int = 2,
        entanglement: str = 'full',
        cache_dir: str = 'cache/kernels'
    ):
        """
        Args:
            n_qubits: Number of qubits (must match latent dimension)
            feature_map_type: Type of feature map ('zz', 'pauli', 'custom')
            reps: Number of repetitions in feature map
            entanglement: Entanglement pattern ('full', 'linear', 'circular')
            cache_dir: Directory to store cached kernel matrices
        """
        if not QISKIT_AVAILABLE:
            raise ImportError("Qiskit is required for quantum kernel operations.")
        
        self.n_qubits = n_qubits
        self.feature_map_type = feature_map_type
        self.reps = reps
        self.entanglement = entanglement
        self.cache_dir = cache_dir
        
        os.makedirs(cache_dir, exist_ok=True)
        
        # Create feature map
        self.feature_map = self._create_feature_map()
        
        # Create quantum kernel
        self.backend = AerSimulator()
        self.quantum_kernel = FidelityQuantumKernel(
            feature_map=self.feature_map,
            # You can use sampler from qiskit primitives if needed
        )
        
        print(f"Quantum Kernel initialized:")
        print(f"  Qubits: {n_qubits}")
        print(f"  Feature Map: {feature_map_type.upper()}")
        print(f"  Reps: {reps}, Entanglement: {entanglement}")
    
    def _create_feature_map(self) -> QuantumCircuit:
        """Create quantum feature map based on type."""
        if self.feature_map_type == 'zz':
            return ZZFeatureMap(
                feature_dimension=self.n_qubits,
                reps=self.reps,
                entanglement=self.entanglement,
                insert_barriers=True
            )
        elif self.feature_map_type == 'pauli':
            return PauliFeatureMap(
                feature_dimension=self.n_qubits,
                reps=self.reps,
                entanglement=self.entanglement,
                paulis=['Z', 'ZZ']
            )
        else:
            raise ValueError(f"Unknown feature map type: {self.feature_map_type}")
    
    def _get_cache_key(self, X: np.ndarray, Y: Optional[np.ndarray] = None) -> str:
        """
        Generate unique cache key for kernel matrix.
        
        Args:
            X: First dataset
            Y: Second dataset (optional, for train-test kernels)
        
        Returns:
            MD5 hash string
        """
        # Create a unique identifier based on data and parameters
        data_str = f"{X.tobytes()}"
        if Y is not None:
            data_str += f"{Y.tobytes()}"
        
        params_str = f"{self.feature_map_type}_{self.reps}_{self.entanglement}_{self.n_qubits}"
        
        combined = data_str + params_str
        return hashlib.md5(combined.encode()).hexdigest()
    
    def compute_kernel_matrix(
        self,
        X_train: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        use_cache: bool = True
    ) -> np.ndarray:
        """
        Compute quantum kernel matrix with caching support.
        
        Args:
            X_train: Training data (N, 4)
            X_test: Test data (M, 4). If None, computes K(X_train, X_train)
            use_cache: If True, use cached matrices if available
        
        Returns:
            Kernel matrix of shape (N, N) or (M, N)
        """
        # Generate cache key
        cache_key = self._get_cache_key(X_train, X_test)
        cache_file = os.path.join(self.cache_dir, f"kernel_{cache_key}.pkl")
        
        # Try to load from cache
        if use_cache and os.path.exists(cache_file):
            print(f"Loading cached kernel matrix from {cache_file}")
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        
        # Compute kernel matrix
        print(f"Computing quantum kernel matrix...")
        if X_test is None:
            # Symmetric kernel K(X_train, X_train)
            kernel_matrix = self.quantum_kernel.evaluate(x_vec=X_train)
            print(f"  Computed symmetric kernel: {kernel_matrix.shape}")
        else:
            # Asymmetric kernel K(X_test, X_train)
            kernel_matrix = self.quantum_kernel.evaluate(x_vec=X_test, y_vec=X_train)
            print(f"  Computed asymmetric kernel: {kernel_matrix.shape}")
        
        # Save to cache
        if use_cache:
            with open(cache_file, 'wb') as f:
                pickle.dump(kernel_matrix, f)
            print(f"  Cached to {cache_file}")
        
        return kernel_matrix
    
    def compute_kernel_alignment(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> float:
        """
        Compute Kernel Target Alignment (KTA) score.
        
        KTA measures how well the kernel matrix aligns with the target labels.
        Higher values (closer to 1) indicate better alignment.
        
        Args:
            X: Feature data (N, 4)
            y: Target labels (N,)
        
        Returns:
            Alignment score in [0, 1]
        """
        print("Computing Quantum Kernel Alignment...")
        
        # Compute kernel matrix
        K = self.compute_kernel_matrix(X, use_cache=False)
        
        # Create ideal kernel matrix from labels
        # K_ideal[i,j] = 1 if y[i] == y[j], else -1
        y_matrix = np.outer(y, y)
        K_ideal = 2 * (y_matrix == 1).astype(float) - 1
        
        # Compute alignment: <K, K_ideal> / (||K|| * ||K_ideal||)
        alignment = np.sum(K * K_ideal) / (np.linalg.norm(K, 'fro') * np.linalg.norm(K_ideal, 'fro'))
        
        print(f"  Kernel Alignment Score: {alignment:.4f}")
        return alignment
    
    def visualize_feature_map(self) -> QuantumCircuit:
        """
        Get the quantum feature map circuit for visualization.
        
        Returns:
            Quantum circuit
        """
        return self.feature_map
    
    def clear_cache(self):
        """Clear all cached kernel matrices."""
        import shutil
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
            os.makedirs(self.cache_dir)
            print("Kernel cache cleared.")


class QuantumSVM:
    """
    Quantum Support Vector Machine using precomputed quantum kernels.
    """
    
    def __init__(
        self,
        kernel_builder: QuantumKernelBuilder,
        C: float = 1.0,
        use_cache: bool = True
    ):
        """
        Args:
            kernel_builder: QuantumKernelBuilder instance
            C: Regularization parameter for SVM
            use_cache: Use cached kernel matrices
        """
        self.kernel_builder = kernel_builder
        self.C = C
        self.use_cache = use_cache
        
        # SVM with precomputed kernel
        self.svm = SVC(kernel='precomputed', C=C, probability=True)
        
        # Store training data for kernel computation
        self.X_train = None
        self.y_train = None
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Train QSVM.
        
        Args:
            X_train: Training features (N, 4)
            y_train: Training labels (N,)
        """
        print(f"\n--- Training Quantum SVM ---")
        print(f"  Training samples: {len(X_train)}")
        
        # Store training data
        self.X_train = X_train
        self.y_train = y_train
        
        # Compute training kernel matrix
        K_train = self.kernel_builder.compute_kernel_matrix(
            X_train, 
            use_cache=self.use_cache
        )
        
        # Train SVM
        print("  Training SVM with quantum kernel...")
        self.svm.fit(K_train, y_train)
        
        # Evaluate on training set
        y_pred = self.svm.predict(K_train)
        train_acc = accuracy_score(y_train, y_pred)
        print(f"  Training Accuracy: {train_acc:.4f}")
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Predict using QSVM.
        
        Args:
            X_test: Test features (M, 4)
        
        Returns:
            Predictions (M,)
        """
        # Compute test kernel matrix K(X_test, X_train)
        K_test = self.kernel_builder.compute_kernel_matrix(
            self.X_train,
            X_test,
            use_cache=self.use_cache
        )
        
        return self.svm.predict(K_test)
    
    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """
        Predict probabilities using QSVM.
        
        Args:
            X_test: Test features (M, 4)
        
        Returns:
            Probability estimates (M, 2)
        """
        K_test = self.kernel_builder.compute_kernel_matrix(
            self.X_train,
            X_test,
            use_cache=self.use_cache
        )
        
        return self.svm.predict_proba(K_test)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[float, float]:
        """
        Evaluate QSVM on test set.
        
        Args:
            X_test: Test features (M, 4)
            y_test: Test labels (M,)
        
        Returns:
            (accuracy, f1_score)
        """
        print(f"\n--- Evaluating Quantum SVM ---")
        print(f"  Test samples: {len(X_test)}")
        
        y_pred = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='binary')
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Normal', 'Attack']))
        
        return accuracy, f1
    
    def save_model(self, path: str):
        """Save the trained SVM model."""
        model_data = {
            'svm': self.svm,
            'X_train': self.X_train,
            'y_train': self.y_train
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"QSVM model saved to {path}")
    
    def load_model(self, path: str):
        """Load a trained SVM model."""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.svm = model_data['svm']
        self.X_train = model_data['X_train']
        self.y_train = model_data['y_train']
        print(f"QSVM model loaded from {path}")


if __name__ == "__main__":
    # Example usage
    if not QISKIT_AVAILABLE:
        print("Qiskit not available. Cannot run quantum kernel demo.")
        exit(1)
    
    print("Quantum Kernel Module")
    print("=" * 50)
    
    # Create mock 4D latent data
    np.random.seed(42)
    n_train, n_test = 100, 50
    n_qubits = 4
    
    # Generate data in [0, pi] range (quantum encoding compatible)
    X_train = np.random.rand(n_train, n_qubits) * np.pi
    y_train = np.random.randint(0, 2, n_train)
    X_test = np.random.rand(n_test, n_qubits) * np.pi
    y_test = np.random.randint(0, 2, n_test)
    
    print(f"Mock data: X_train={X_train.shape}, y_train={y_train.shape}")
    
    # Create quantum kernel builder
    kernel_builder = QuantumKernelBuilder(
        n_qubits=4,
        feature_map_type='zz',
        reps=2,
        entanglement='full'
    )
    
    # Visualize feature map
    print("\nFeature Map Circuit:")
    print(kernel_builder.visualize_feature_map())
    
    # Compute kernel alignment
    alignment = kernel_builder.compute_kernel_alignment(X_train[:20], y_train[:20])
    
    # Create and train QSVM
    qsvm = QuantumSVM(kernel_builder, C=1.0)
    qsvm.fit(X_train[:50], y_train[:50])  # Use small subset for demo
    
    # Evaluate
    qsvm.evaluate(X_test[:20], y_test[:20])
    
    print("\nQuantum module ready!")
