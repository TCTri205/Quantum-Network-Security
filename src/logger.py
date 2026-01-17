"""
Logging and Metrics Tracking Module

This module provides utilities for tracking:
- Cascade efficiency metrics (easy vs hard sample distribution)
- Training/inference time
- Model performance metrics
- Experiment results

All logs are saved to both console and file for reproducibility.
"""

import logging
import os
import json
import time
from datetime import datetime
from typing import Dict, Any, Optional
import numpy as np


class ExperimentLogger:
    """
    Centralized logger for experiment tracking and metrics.
    """
    
    def __init__(
        self,
        experiment_name: str,
        log_dir: str = "logs",
        console_output: bool = True,
        log_level: str = "INFO"
    ):
        """
        Initialize experiment logger.
        
        Args:
            experiment_name: Name of the experiment
            log_dir: Directory to save log files
            console_output: If True, also output to console
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.experiment_name = experiment_name
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # Create timestamped log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(log_dir, f"{experiment_name}_{timestamp}.log")
        
        # Setup logger
        self.logger = logging.getLogger(experiment_name)
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        # File handler
        file_handler = logging.FileHandler(self.log_file)
        file_handler.setLevel(getattr(logging, log_level.upper()))
        
        # Console handler
        if console_output:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(getattr(logging, log_level.upper()))
            self.logger.addHandler(console_handler)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        if console_output:
            console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        
        # Metrics storage
        self.metrics = {
            'cascade_stats': {},
            'training_time': {},
            'evaluation_metrics': {},
            'system_config': {}
        }
        
        # Start time
        self.experiment_start_time = time.time()
        
        self.logger.info("=" * 70)
        self.logger.info(f"Experiment: {experiment_name}")
        self.logger.info(f"Log file: {self.log_file}")
        self.logger.info("=" * 70)
    
    def log_config(self, config: Dict[str, Any]):
        """
        Log system configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.logger.info("\n--- System Configuration ---")
        self.metrics['system_config'] = config
        
        for section, params in config.items():
            self.logger.info(f"\n[{section.upper()}]")
            if isinstance(params, dict):
                for key, value in params.items():
                    self.logger.info(f"  {key}: {value}")
            else:
                self.logger.info(f"  {params}")
    
    def log_cascade_stats(
        self,
        stage: str,
        n_easy: int,
        n_hard: int,
        easy_accuracy: Optional[float] = None
    ):
        """
        Log cascade filter statistics.
        
        Args:
            stage: 'train' or 'test'
            n_easy: Number of easy samples
            n_hard: Number of hard samples
            easy_accuracy: Accuracy on easy samples (optional)
        """
        total = n_easy + n_hard
        efficiency = n_easy / total * 100 if total > 0 else 0
        
        self.logger.info(f"\n--- Cascade Statistics ({stage.upper()}) ---")
        self.logger.info(f"  Total samples: {total}")
        self.logger.info(f"  Easy samples (Classical): {n_easy} ({efficiency:.1f}%)")
        self.logger.info(f"  Hard samples (Quantum): {n_hard} ({100-efficiency:.1f}%)")
        
        if easy_accuracy is not None:
            self.logger.info(f"  Easy samples accuracy: {easy_accuracy:.4f}")
        
        # Store metrics
        self.metrics['cascade_stats'][stage] = {
            'n_easy': n_easy,
            'n_hard': n_hard,
            'cascade_efficiency': efficiency,
            'easy_accuracy': easy_accuracy
        }
    
    def log_training_time(self, component: str, duration: float):
        """
        Log training time for a component.
        
        Args:
            component: Name of component (e.g., 'classical_filter', 'autoencoder')
            duration: Training duration in seconds
        """
        self.logger.info(f"  {component} training time: {duration:.2f}s")
        self.metrics['training_time'][component] = duration
    
    def log_evaluation_metrics(
        self,
        stage: str,
        metrics: Dict[str, Any]
    ):
        """
        Log evaluation metrics.
        
        Args:
            stage: 'train', 'val', or 'test'
            metrics: Dictionary of metrics
        """
        self.logger.info(f"\n--- Evaluation Metrics ({stage.upper()}) ---")
        
        for metric_name, value in metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                self.logger.info(f"  {metric_name}: {value:.4f}")
            elif isinstance(value, np.ndarray):
                self.logger.info(f"  {metric_name}:")
                self.logger.info(f"\n{value}")
            else:
                self.logger.info(f"  {metric_name}: {value}")
        
        # Store metrics
        self.metrics['evaluation_metrics'][stage] = {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in metrics.items()
        }
    
    def log_model_performance(
        self,
        accuracy: float,
        f1_score: float,
        precision: float,
        recall: float,
        inference_time: Optional[float] = None
    ):
        """
        Log model performance summary.
        
        Args:
            accuracy: Accuracy score
            f1_score: F1 score
            precision: Precision score
            recall: Recall score
            inference_time: Inference time in seconds (optional)
        """
        self.logger.info("\n" + "=" * 70)
        self.logger.info("FINAL MODEL PERFORMANCE")
        self.logger.info("=" * 70)
        self.logger.info(f"  Accuracy:  {accuracy:.4f}")
        self.logger.info(f"  F1-Score:  {f1_score:.4f}")
        self.logger.info(f"  Precision: {precision:.4f}")
        self.logger.info(f"  Recall:    {recall:.4f}")
        
        if inference_time is not None:
            self.logger.info(f"  Inference Time: {inference_time:.2f}s")
    
    def log_error(self, error_msg: str, exception: Optional[Exception] = None):
        """
        Log error message.
        
        Args:
            error_msg: Error description
            exception: Exception object (optional)
        """
        self.logger.error(f"ERROR: {error_msg}")
        if exception:
            self.logger.error(f"Exception: {str(exception)}")
    
    def save_metrics(self, output_path: Optional[str] = None):
        """
        Save all collected metrics to JSON file.
        
        Args:
            output_path: Path to save metrics (optional)
        """
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(
                self.log_dir,
                f"{self.experiment_name}_metrics_{timestamp}.json"
            )
        
        # Add experiment duration
        self.metrics['experiment_duration'] = time.time() - self.experiment_start_time
        
        # Save to JSON
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        
        self.logger.info(f"\nMetrics saved to {output_path}")
        return output_path
    
    def close(self):
        """Close the logger and save final metrics."""
        self.logger.info("\n" + "=" * 70)
        self.logger.info(f"Experiment Duration: {time.time() - self.experiment_start_time:.2f}s")
        self.logger.info("=" * 70)
        
        # Save metrics
        self.save_metrics()
        
        # Close handlers
        for handler in self.logger.handlers:
            handler.close()


class CascadeMetricsTracker:
    """
    Specialized tracker for cascade efficiency metrics.
    """
    
    def __init__(self):
        """Initialize cascade metrics tracker."""
        self.metrics = {
            'train': {'easy': 0, 'hard': 0},
            'test': {'easy': 0, 'hard': 0},
            'efficiency': {},
            'time_savings': {}
        }
    
    def update(self, stage: str, n_easy: int, n_hard: int):
        """
        Update cascade metrics.
        
        Args:
            stage: 'train' or 'test'
            n_easy: Number of easy samples
            n_hard: Number of hard samples
        """
        self.metrics[stage]['easy'] = n_easy
        self.metrics[stage]['hard'] = n_hard
        
        total = n_easy + n_hard
        if total > 0:
            self.metrics['efficiency'][stage] = n_easy / total * 100
    
    def compute_time_savings(
        self,
        classical_time_per_sample: float,
        quantum_time_per_sample: float
    ) -> float:
        """
        Compute estimated time savings from cascade architecture.
        
        Args:
            classical_time_per_sample: Time per sample for classical (ms)
            quantum_time_per_sample: Time per sample for quantum (ms)
        
        Returns:
            Time savings percentage
        """
        # Calculate time for cascade vs full quantum
        n_test = self.metrics['test']['easy'] + self.metrics['test']['hard']
        
        # Cascade time
        cascade_time = (
            self.metrics['test']['easy'] * classical_time_per_sample +
            self.metrics['test']['hard'] * quantum_time_per_sample
        )
        
        # Full quantum time
        full_quantum_time = n_test * quantum_time_per_sample
        
        # Savings
        if full_quantum_time > 0:
            savings = (1 - cascade_time / full_quantum_time) * 100
        else:
            savings = 0
        
        self.metrics['time_savings'] = {
            'cascade_time_ms': cascade_time,
            'full_quantum_time_ms': full_quantum_time,
            'savings_percentage': savings
        }
        
        return savings
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of cascade metrics."""
        return self.metrics


if __name__ == "__main__":
    # Example usage
    print("Experiment Logger Module")
    print("=" * 70)
    
    # Create logger
    logger = ExperimentLogger("test_experiment", log_dir="logs")
    
    # Log configuration
    config = {
        'classical': {'n_estimators': 200, 'max_depth': 20},
        'quantum': {'n_qubits': 4, 'reps': 2}
    }
    logger.log_config(config)
    
    # Log cascade stats
    logger.log_cascade_stats('train', n_easy=800, n_hard=200, easy_accuracy=0.95)
    logger.log_cascade_stats('test', n_easy=400, n_hard=100, easy_accuracy=0.93)
    
    # Log training time
    logger.log_training_time('classical_filter', 10.5)
    logger.log_training_time('autoencoder', 45.2)
    logger.log_training_time('qsvm', 120.8)
    
    # Log evaluation
    metrics = {
        'accuracy': 0.9456,
        'f1_score': 0.9312,
        'confusion_matrix': np.array([[450, 50], [30, 470]])
    }
    logger.log_evaluation_metrics('test', metrics)
    
    # Log final performance
    logger.log_model_performance(0.9456, 0.9312, 0.9400, 0.9225, 5.2)
    
    # Close and save
    logger.close()
    
    print("\nLogger module ready!")
