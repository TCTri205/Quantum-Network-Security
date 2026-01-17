"""
Classical Filter Module for Hybrid Cascade Architecture

This module implements Stage 1 of the Cascade system:
- Uses Random Forest to classify "easy" samples (high confidence)
- Identifies "hard" samples (low confidence) to pass to Quantum Pipeline

The filter reduces computational load by ~80-90% by handling
the majority of simple cases classically.

Reference: System Design V3 - Hybrid Cascade Architecture
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from typing import Tuple, Optional
import pickle
import os


class CascadeFilter:
    """
    Classical Random Forest filter for the Cascade Architecture.
    
    Workflow:
    1. Train RF on full training set
    2. Classify samples with confidence threshold
    3. High-confidence predictions -> Final decision (Stage 1)
    4. Low-confidence predictions -> Pass to Quantum (Stage 2)
    """
    
    def __init__(
        self,
        uncertainty_threshold: float = 0.85,
        n_estimators: int = 200,
        max_depth: int = 20,
        min_samples_split: int = 10,
        random_state: int = 42
    ):
        """
        Args:
            uncertainty_threshold: Confidence threshold (default 0.85)
                                   If max(predict_proba) < threshold, sample is "hard"
            n_estimators: Number of trees in Random Forest
            max_depth: Maximum depth of trees
            min_samples_split: Minimum samples required to split a node
            random_state: Random seed for reproducibility
        """
        self.uncertainty_threshold = uncertainty_threshold
        self.rf_model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1,  # Use all CPU cores
            class_weight='balanced'  # Handle class imbalance
        )
        
        # Statistics tracking
        self.stats = {
            'n_easy': 0,
            'n_hard': 0,
            'easy_accuracy': 0.0,
            'cascade_efficiency': 0.0
        }
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Train the Random Forest classifier.
        
        Args:
            X_train: Training features (N, D)
            y_train: Training labels (N,)
        """
        print("Training Classical Filter (Random Forest)...")
        self.rf_model.fit(X_train, y_train)
        
        # Compute training accuracy
        y_pred = self.rf_model.predict(X_train)
        train_acc = accuracy_score(y_train, y_pred)
        train_f1 = f1_score(y_train, y_pred, average='binary')
        
        print(f"  Training Accuracy: {train_acc:.4f}")
        print(f"  Training F1-Score: {train_f1:.4f}")
        print(f"  Model ready with {self.rf_model.n_estimators} trees")
    
    def predict_with_confidence(
        self, 
        X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict with confidence scores to identify easy/hard samples.
        
        Args:
            X: Input features (N, D)
        
        Returns:
            predictions: Class predictions (N,)
            confidences: Maximum probability for each prediction (N,)
            is_hard: Boolean mask indicating hard samples (N,)
        """
        # Get probability predictions
        probas = self.rf_model.predict_proba(X)  # Shape: (N, 2)
        
        # Predicted class is argmax
        predictions = np.argmax(probas, axis=1)
        
        # Confidence is the maximum probability
        confidences = np.max(probas, axis=1)
        
        # Hard samples are those with confidence below threshold
        is_hard = confidences < self.uncertainty_threshold
        
        return predictions, confidences, is_hard
    
    def filter_easy_hard(
        self,
        X: np.ndarray,
        y_true: Optional[np.ndarray] = None
    ) -> Tuple[dict, dict]:
        """
        Separate samples into easy (high confidence) and hard (low confidence).
        
        Args:
            X: Input features (N, D)
            y_true: True labels (optional, for evaluation)
        
        Returns:
            easy_samples: Dictionary with keys ['X', 'predictions', 'confidences', 'indices']
            hard_samples: Dictionary with keys ['X', 'predictions', 'confidences', 'indices']
        """
        predictions, confidences, is_hard = self.predict_with_confidence(X)
        
        # Separate indices
        easy_indices = np.where(~is_hard)[0]
        hard_indices = np.where(is_hard)[0]
        
        # Create sample dictionaries
        easy_samples = {
            'X': X[easy_indices],
            'predictions': predictions[easy_indices],
            'confidences': confidences[easy_indices],
            'indices': easy_indices
        }
        
        hard_samples = {
            'X': X[hard_indices],
            'predictions': predictions[hard_indices],
            'confidences': confidences[hard_indices],
            'indices': hard_indices
        }
        
        # Update statistics
        self.stats['n_easy'] = len(easy_indices)
        self.stats['n_hard'] = len(hard_indices)
        self.stats['cascade_efficiency'] = len(easy_indices) / len(X) * 100
        
        # If ground truth provided, evaluate easy samples
        if y_true is not None:
            if len(easy_indices) > 0:
                easy_accuracy = accuracy_score(
                    y_true[easy_indices], 
                    predictions[easy_indices]
                )
                self.stats['easy_accuracy'] = easy_accuracy
            else:
                self.stats['easy_accuracy'] = 0.0
        
        print(f"\n--- Cascade Filter Statistics ---")
        print(f"  Easy samples (High confidence): {self.stats['n_easy']} ({self.stats['cascade_efficiency']:.1f}%)")
        print(f"  Hard samples (Low confidence): {self.stats['n_hard']} ({100-self.stats['cascade_efficiency']:.1f}%)")
        if y_true is not None and self.stats['n_easy'] > 0:
            print(f"  Easy samples accuracy: {self.stats['easy_accuracy']:.4f}")
        
        return easy_samples, hard_samples
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray):
        """
        Evaluate the classifier on test set.
        
        Args:
            X_test: Test features (N, D)
            y_test: Test labels (N,)
        """
        y_pred = self.rf_model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='binary')
        
        print(f"\n--- Classical Filter Evaluation ---")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Normal', 'Attack']))
        
        return accuracy, f1
    
    def get_feature_importance(self, feature_names: Optional[list] = None) -> dict:
        """
        Get feature importance from the Random Forest.
        
        Args:
            feature_names: List of feature names (optional)
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        importances = self.rf_model.feature_importances_
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(importances))]
        
        # Sort by importance
        importance_dict = dict(zip(feature_names, importances))
        importance_dict = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        
        print("\n--- Top 10 Most Important Features ---")
        for i, (name, score) in enumerate(list(importance_dict.items())[:10], 1):
            print(f"  {i}. {name}: {score:.4f}")
        
        return importance_dict
    
    def save_model(self, path: str):
        """Save the trained Random Forest model."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.rf_model, f)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a trained Random Forest model."""
        with open(path, 'rb') as f:
            self.rf_model = pickle.load(f)
        print(f"Model loaded from {path}")


class AdaptiveThresholdFilter(CascadeFilter):
    """
    Enhanced Cascade Filter with adaptive threshold based on validation set.
    
    This variant automatically tunes the uncertainty threshold to achieve
    a target cascade efficiency (e.g., filter 85% of samples).
    """
    
    def __init__(
        self,
        target_efficiency: float = 0.85,
        **kwargs
    ):
        """
        Args:
            target_efficiency: Target percentage of samples to filter (0-1)
            **kwargs: Arguments for CascadeFilter
        """
        super().__init__(**kwargs)
        self.target_efficiency = target_efficiency
    
    def tune_threshold(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        min_easy_accuracy: float = 0.95
    ):
        """
        Automatically tune uncertainty threshold on validation set.
        
        Args:
            X_val: Validation features
            y_val: Validation labels
            min_easy_accuracy: Minimum required accuracy for easy samples
        """
        print(f"\nTuning uncertainty threshold (target efficiency: {self.target_efficiency*100:.0f}%)...")
        
        # Get predictions and confidences
        predictions, confidences, _ = self.predict_with_confidence(X_val)
        
        # Try different thresholds
        best_threshold = self.uncertainty_threshold
        best_score = 0
        
        for threshold in np.arange(0.6, 0.99, 0.05):
            is_easy = confidences >= threshold
            n_easy = np.sum(is_easy)
            
            if n_easy == 0:
                continue
            
            # Calculate easy accuracy
            easy_acc = accuracy_score(y_val[is_easy], predictions[is_easy])
            efficiency = n_easy / len(X_val)
            
            # Score based on efficiency and accuracy
            if easy_acc >= min_easy_accuracy:
                score = efficiency
                
                if score > best_score and abs(efficiency - self.target_efficiency) < 0.1:
                    best_score = score
                    best_threshold = threshold
        
        self.uncertainty_threshold = best_threshold
        
        print(f"  Optimal threshold: {best_threshold:.2f}")
        print(f"  Expected efficiency: {best_score*100:.1f}%")


if __name__ == "__main__":
    # Example usage
    print("Classical Cascade Filter Module")
    print("=" * 50)
    
    # Create mock data
    np.random.seed(42)
    n_train, n_test = 1000, 500
    n_features = 20
    
    X_train = np.random.randn(n_train, n_features)
    y_train = np.random.randint(0, 2, n_train)
    X_test = np.random.randn(n_test, n_features)
    y_test = np.random.randint(0, 2, n_test)
    
    print(f"Mock data: X_train={X_train.shape}, y_train={y_train.shape}")
    
    # Create and train filter
    cascade_filter = CascadeFilter(uncertainty_threshold=0.85, n_estimators=100)
    cascade_filter.fit(X_train, y_train)
    
    # Evaluate
    cascade_filter.evaluate(X_test, y_test)
    
    # Filter easy/hard samples
    easy_samples, hard_samples = cascade_filter.filter_easy_hard(X_test, y_test)
    
    print(f"\n--- Sample Distribution ---")
    print(f"  Easy samples: {len(easy_samples['X'])} ({len(easy_samples['X'])/len(X_test)*100:.1f}%)")
    print(f"  Hard samples: {len(hard_samples['X'])} ({len(hard_samples['X'])/len(X_test)*100:.1f}%)")
    
    # Get feature importance
    cascade_filter.get_feature_importance()
    
    # Test adaptive threshold
    print("\n" + "=" * 50)
    print("Testing Adaptive Threshold Filter")
    
    adaptive_filter = AdaptiveThresholdFilter(target_efficiency=0.85, n_estimators=100)
    adaptive_filter.fit(X_train, y_train)
    
    # Tune on validation set (using test as val for demo)
    adaptive_filter.tune_threshold(X_test, y_test)
    
    # Re-filter with tuned threshold
    easy_samples, hard_samples = adaptive_filter.filter_easy_hard(X_test, y_test)
    
    print("\nClassical filter module ready!")
