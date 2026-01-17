"""
Hybrid Cascade Classifier - Main Orchestrator

This module implements the complete Hybrid Cascade Architecture:

Pipeline Flow:
1. Preprocessing: Feature Engineering + Encoding + Scaling + SelectKBest (20 features)
2. Stage 1 (Classical Filter): Random Forest filters "easy" samples
3. Stage 2 (Quantum Pipeline for "hard" samples):
   - Supervised Autoencoder: 20 -> 4 latent features
   - Quantum Kernel: QSVM on latent space
4. Final Decision: Merge predictions from both stages

Reference: System Design V3 - Hybrid Cascade Architecture
"""

import numpy as np
from typing import Tuple, Dict, Optional
import time
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import pickle
import os

# Import custom modules
from .classical import CascadeFilter
from .reduction import SupervisedAutoencoder, SupervisedAutoencoderTrainer, LatentTransformer
from .quantum import QuantumKernelBuilder, QuantumSVM


class HybridCascadeClassifier:
    """
    Complete Hybrid Cascade System integrating Classical and Quantum components.
    
    Architecture:
        Input (N, 20) 
        -> Classical Filter 
        -> Easy (80-90%): Direct classification
        -> Hard (10-20%): Autoencoder (20->4) -> QSVM -> Classification
        -> Merged Output
    """
    
    def __init__(
        self,
        # Classical Filter parameters
        uncertainty_threshold: float = 0.85,
        n_estimators: int = 200,
        rf_max_depth: int = 20,
        
        # Autoencoder parameters
        latent_dim: int = 4,
        ae_hidden_dims: list = None,
        ae_epochs: int = 50,
        ae_lr: float = 0.001,
        
        # Quantum parameters
        n_qubits: int = 4,
        feature_map: str = 'zz',
        qkernel_reps: int = 2,
        qkernel_entanglement: str = 'full',
        
        # SVM parameters
        svm_C: float = 1.0,
        
        # System parameters
        use_quantum: bool = True,
        use_kernel_cache: bool = True,
        device: str = 'cpu',
        verbose: bool = True
    ):
        """
        Initialize the Hybrid Cascade Classifier.
        
        Args:
            uncertainty_threshold: Confidence threshold for cascade filter
            n_estimators: Number of trees in Random Forest
            rf_max_depth: Max depth of RF trees
            latent_dim: Latent dimension (must equal n_qubits)
            ae_hidden_dims: Hidden layer dimensions for autoencoder
            ae_epochs: Training epochs for autoencoder
            ae_lr: Learning rate for autoencoder
            n_qubits: Number of qubits
            feature_map: Quantum feature map type ('zz', 'pauli')
            qkernel_reps: Repetitions in quantum feature map
            qkernel_entanglement: Entanglement pattern
            svm_C: SVM regularization parameter
            use_quantum: If False, use classical SVM for hard samples
            use_kernel_cache: Cache quantum kernel matrices
            device: 'cpu' or 'cuda' for PyTorch
            verbose: Print progress messages
        """
        assert latent_dim == n_qubits, "Latent dimension must equal number of qubits"
        
        self.uncertainty_threshold = uncertainty_threshold
        self.latent_dim = latent_dim
        self.use_quantum = use_quantum
        self.verbose = verbose
        self.device = device
        
        # Stage 1: Classical Filter
        self.cascade_filter = CascadeFilter(
            uncertainty_threshold=uncertainty_threshold,
            n_estimators=n_estimators,
            max_depth=rf_max_depth
        )
        
        # Stage 2a: Supervised Autoencoder
        self.autoencoder = SupervisedAutoencoder(
            input_dim=20,
            latent_dim=latent_dim,
            hidden_dims=ae_hidden_dims
        )
        self.ae_trainer = SupervisedAutoencoderTrainer(
            model=self.autoencoder,
            learning_rate=ae_lr,
            device=device
        )
        self.ae_transformer = None  # Will be set after training
        
        # Stage 2b: Quantum Kernel & QSVM
        if use_quantum:
            try:
                self.kernel_builder = QuantumKernelBuilder(
                    n_qubits=n_qubits,
                    feature_map_type=feature_map,
                    reps=qkernel_reps,
                    entanglement=qkernel_entanglement
                )
                self.qsvm = QuantumSVM(
                    kernel_builder=self.kernel_builder,
                    C=svm_C,
                    use_cache=use_kernel_cache
                )
            except ImportError:
                print("Warning: Qiskit not available. Falling back to classical SVM.")
                self.use_quantum = False
                from sklearn.svm import SVC
                self.qsvm = SVC(kernel='rbf', C=svm_C, probability=True)
        else:
            # Fallback: Classical SVM with RBF kernel
            from sklearn.svm import SVC
            self.qsvm = SVC(kernel='rbf', C=svm_C, probability=True)
        
        # Training metadata
        self.X_train_selected = None  # Store 20D training data
        self.training_time = {}
        self.cascade_stats = {}
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ):
        """
        Train the complete Hybrid Cascade System.
        
        Args:
            X_train: Training features after SelectKBest (N, 20)
            y_train: Training labels (N,)
            X_val: Validation features (M, 20) - optional
            y_val: Validation labels (M,) - optional
        """
        if self.verbose:
            print("\n" + "=" * 70)
            print("TRAINING HYBRID CASCADE CLASSIFIER")
            print("=" * 70)
        
        self.X_train_selected = X_train
        total_start = time.time()
        
        # ===== STAGE 1: Train Classical Filter =====
        if self.verbose:
            print("\n[STAGE 1] Training Classical Cascade Filter...")
        
        stage1_start = time.time()
        self.cascade_filter.fit(X_train, y_train)
        self.training_time['classical_filter'] = time.time() - stage1_start
        
        # Filter training data into easy/hard
        easy_samples, hard_samples = self.cascade_filter.filter_easy_hard(X_train, y_train)
        
        # Store cascade statistics
        self.cascade_stats['n_train_easy'] = len(easy_samples['X'])
        self.cascade_stats['n_train_hard'] = len(hard_samples['X'])
        self.cascade_stats['train_cascade_efficiency'] = (
            self.cascade_stats['n_train_easy'] / len(X_train) * 100
        )
        
        if self.verbose:
            print(f"\nCascade Training Statistics:")
            print(f"  Easy samples: {self.cascade_stats['n_train_easy']} "
                  f"({self.cascade_stats['train_cascade_efficiency']:.1f}%)")
            print(f"  Hard samples: {self.cascade_stats['n_train_hard']} "
                  f"({100 - self.cascade_stats['train_cascade_efficiency']:.1f}%)")
        
        # ===== STAGE 2a: Train Autoencoder on Hard Samples =====
        if len(hard_samples['X']) > 0:
            if self.verbose:
                print("\n[STAGE 2a] Training Supervised Autoencoder on Hard Samples...")
            
            stage2a_start = time.time()
            
            # Get hard sample labels
            hard_labels = y_train[hard_samples['indices']]
            
            # Split hard samples for autoencoder training/validation
            if X_val is not None and y_val is not None:
                # Use provided validation set
                X_ae_train, y_ae_train = hard_samples['X'], hard_labels
                X_ae_val, y_ae_val = X_val, y_val
            else:
                # Split hard samples 80/20
                split_idx = int(0.8 * len(hard_samples['X']))
                X_ae_train = hard_samples['X'][:split_idx]
                y_ae_train = hard_labels[:split_idx]
                X_ae_val = hard_samples['X'][split_idx:]
                y_ae_val = hard_labels[split_idx:]
            
            # Train autoencoder
            self.ae_trainer.fit(
                X_ae_train, y_ae_train,
                X_ae_val, y_ae_val,
                epochs=50,
                batch_size=64,
                verbose=self.verbose
            )
            
            self.training_time['autoencoder'] = time.time() - stage2a_start
            
            # Create transformer
            self.ae_transformer = LatentTransformer(self.autoencoder, device=self.device)
            
            # ===== STAGE 2b: Train QSVM on Latent Space =====
            if self.verbose:
                print("\n[STAGE 2b] Training Quantum SVM on Latent Representations...")
            
            stage2b_start = time.time()
            
            # Transform hard samples to latent space
            X_hard_latent = self.ae_transformer.transform(hard_samples['X'])
            
            # Train QSVM
            if self.use_quantum:
                self.qsvm.fit(X_hard_latent, hard_labels)
            else:
                # Classical SVM fallback
                self.qsvm.fit(X_hard_latent, hard_labels)
            
            self.training_time['qsvm'] = time.time() - stage2b_start
        else:
            if self.verbose:
                print("\n[INFO] No hard samples found. Only classical filter will be used.")
        
        # Total training time
        self.training_time['total'] = time.time() - total_start
        
        if self.verbose:
            print("\n" + "=" * 70)
            print("TRAINING COMPLETED")
            print("=" * 70)
            print(f"Total Training Time: {self.training_time['total']:.2f}s")
            print(f"  - Classical Filter: {self.training_time.get('classical_filter', 0):.2f}s")
            print(f"  - Autoencoder: {self.training_time.get('autoencoder', 0):.2f}s")
            print(f"  - QSVM: {self.training_time.get('qsvm', 0):.2f}s")
    
    def predict(self, X_test: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Predict using the Hybrid Cascade system.
        
        Args:
            X_test: Test features after SelectKBest (M, 20)
        
        Returns:
            predictions: Final predictions (M,)
            metadata: Dictionary with cascade statistics
        """
        n_samples = len(X_test)
        predictions = np.zeros(n_samples, dtype=int)
        
        # Stage 1: Classical Filter
        easy_samples, hard_samples = self.cascade_filter.filter_easy_hard(X_test)
        
        # Easy samples: Use classical predictions directly
        predictions[easy_samples['indices']] = easy_samples['predictions']
        
        # Hard samples: Use Quantum Pipeline
        if len(hard_samples['X']) > 0 and self.ae_transformer is not None:
            # Transform to latent space
            X_hard_latent = self.ae_transformer.transform(hard_samples['X'])
            
            # Predict with QSVM
            hard_predictions = self.qsvm.predict(X_hard_latent)
            predictions[hard_samples['indices']] = hard_predictions
        else:
            # Fallback: Use classical predictions for hard samples too
            predictions[hard_samples['indices']] = hard_samples['predictions']
        
        # Metadata
        metadata = {
            'n_easy': len(easy_samples['X']),
            'n_hard': len(hard_samples['X']),
            'cascade_efficiency': len(easy_samples['X']) / n_samples * 100
        }
        
        return predictions, metadata
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate the Hybrid Cascade system.
        
        Args:
            X_test: Test features (M, 20)
            y_test: Test labels (M,)
        
        Returns:
            Dictionary with evaluation metrics
        """
        if self.verbose:
            print("\n" + "=" * 70)
            print("EVALUATING HYBRID CASCADE CLASSIFIER")
            print("=" * 70)
        
        # Predict
        start_time = time.time()
        y_pred, metadata = self.predict(X_test)
        inference_time = time.time() - start_time
        
        # Compute metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='binary')
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        if self.verbose:
            print(f"\nCascade Test Statistics:")
            print(f"  Easy samples: {metadata['n_easy']} ({metadata['cascade_efficiency']:.1f}%)")
            print(f"  Hard samples: {metadata['n_hard']} ({100-metadata['cascade_efficiency']:.1f}%)")
            print(f"\nPerformance Metrics:")
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  Inference Time: {inference_time:.2f}s")
            print(f"  Avg Time per Sample: {inference_time/len(X_test)*1000:.2f}ms")
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred, target_names=['Normal', 'Attack']))
            print("\nConfusion Matrix:")
            print(conf_matrix)
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'confusion_matrix': conf_matrix,
            'inference_time': inference_time,
            'cascade_efficiency': metadata['cascade_efficiency'],
            'n_easy': metadata['n_easy'],
            'n_hard': metadata['n_hard']
        }
    
    def save_model(self, output_dir: str):
        """
        Save all components of the hybrid system.
        
        Args:
            output_dir: Directory to save models
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save classical filter
        self.cascade_filter.save_model(os.path.join(output_dir, 'cascade_filter.pkl'))
        
        # Save autoencoder
        if self.ae_transformer is not None:
            self.ae_transformer.save_model(os.path.join(output_dir, 'autoencoder.pth'))
        
        # Save QSVM
        if self.use_quantum:
            self.qsvm.save_model(os.path.join(output_dir, 'qsvm.pkl'))
        else:
            with open(os.path.join(output_dir, 'qsvm.pkl'), 'wb') as f:
                pickle.dump(self.qsvm, f)
        
        # Save metadata
        metadata = {
            'training_time': self.training_time,
            'cascade_stats': self.cascade_stats,
            'config': {
                'uncertainty_threshold': self.uncertainty_threshold,
                'latent_dim': self.latent_dim,
                'use_quantum': self.use_quantum
            }
        }
        with open(os.path.join(output_dir, 'metadata.pkl'), 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"\nHybrid Cascade model saved to {output_dir}")
    
    def load_model(self, model_dir: str):
        """
        Load all components of the hybrid system.
        
        Args:
            model_dir: Directory containing saved models
        """
        # Load classical filter
        self.cascade_filter.load_model(os.path.join(model_dir, 'cascade_filter.pkl'))
        
        # Load autoencoder
        ae_path = os.path.join(model_dir, 'autoencoder.pth')
        if os.path.exists(ae_path):
            self.ae_transformer = LatentTransformer(self.autoencoder, device=self.device)
            self.ae_transformer.load_model(ae_path)
        
        # Load QSVM
        qsvm_path = os.path.join(model_dir, 'qsvm.pkl')
        if self.use_quantum:
            self.qsvm.load_model(qsvm_path)
        else:
            with open(qsvm_path, 'rb') as f:
                self.qsvm = pickle.load(f)
        
        # Load metadata
        with open(os.path.join(model_dir, 'metadata.pkl'), 'rb') as f:
            metadata = pickle.load(f)
        
        self.training_time = metadata['training_time']
        self.cascade_stats = metadata['cascade_stats']
        
        print(f"Hybrid Cascade model loaded from {model_dir}")


if __name__ == "__main__":
    # Example usage (requires all dependencies)
    print("Hybrid Cascade Classifier Module")
    print("=" * 70)
    print("This module integrates Classical Filter + Autoencoder + QSVM")
    print("Run via train.py for complete workflow")
