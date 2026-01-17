"""
Main Training Workflow for Hybrid Cascade QSVM System

This script orchestrates the complete pipeline:
1. Load configuration
2. Load and preprocess data
3. Train Hybrid Cascade Classifier
4. Evaluate performance
5. Save models and results

Usage:
    python train.py --config config.yaml
    python train.py --config config.yaml --use-mock-data
    python train.py --config config.yaml --no-quantum
"""

import os
import sys
import argparse
import yaml
import numpy as np
import torch
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import NSL_KDD_Loader
from src.preprocessing import NSL_KDD_Preprocessor
from src.classifier import HybridCascadeClassifier
from src.logger import ExperimentLogger, CascadeMetricsTracker


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def set_random_seeds(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def main(args):
    """Main training workflow."""
    
    # Load configuration
    print("Loading configuration...")
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.use_mock_data:
        config['data']['use_mock_data'] = True
    if args.no_quantum:
        config['hybrid']['use_quantum'] = False
    
    # Set random seeds
    set_random_seeds(config['experiment']['random_seed'])
    
    # Create experiment logger
    experiment_name = config['experiment']['experiment_name']
    if args.name:
        experiment_name = args.name
    
    logger = ExperimentLogger(
        experiment_name=experiment_name,
        log_dir=config['logging'].get('log_file', 'logs').rsplit('/', 1)[0],
        console_output=config['logging']['console_output'],
        log_level=config['logging']['log_level']
    )
    
    logger.logger.info("Starting Hybrid Cascade QSVM Training Pipeline")
    logger.log_config(config)
    
    # Create cascade metrics tracker
    cascade_tracker = CascadeMetricsTracker()
    
    try:
        # ========== STEP 1: Load Data ==========
        logger.logger.info("\n" + "=" * 70)
        logger.logger.info("STEP 1: DATA LOADING")
        logger.logger.info("=" * 70)
        
        data_loader = NSL_KDD_Loader(data_dir=config['data']['data_dir'])
        
        if config['data']['use_mock_data']:
            logger.logger.info("Using MOCK DATA for testing...")
            df_train, df_test = data_loader.load_data(use_mock=True)
        else:
            logger.logger.info("Loading NSL-KDD dataset...")
            # Try to load existing data, download if not found
            try:
                df_train, df_test = data_loader.load_data(use_mock=False)
            except FileNotFoundError:
                logger.logger.info("Data files not found. Downloading...")
                data_loader.download_dataset()
                df_train, df_test = data_loader.load_data(use_mock=False)
        
        logger.logger.info(f"Train samples: {len(df_train)}, Test samples: {len(df_test)}")
        
        # ========== STEP 2: Preprocessing ==========
        logger.logger.info("\n" + "=" * 70)
        logger.logger.info("STEP 2: DATA PREPROCESSING")
        logger.logger.info("=" * 70)
        
        preprocessor = NSL_KDD_Preprocessor(
            target_components=config['autoencoder']['latent_dim'],
            selection_k=config['preprocessing']['selection_k'],
            use_pca=False  # We'll use Autoencoder for final reduction
        )
        
        # Process data (returns SelectKBest output, not PCA)
        X_train, X_test, y_train, y_test = preprocessor.process(
            df_train, df_test, return_intermediate=False
        )
        
        logger.logger.info(f"Preprocessed data shapes:")
        logger.logger.info(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
        logger.logger.info(f"  X_test: {X_test.shape}, y_test: {y_test.shape}")
        
        # Save processed data
        processed_dir = config['data']['processed_dir']
        os.makedirs(processed_dir, exist_ok=True)
        preprocessor.save_processed_data(X_train, X_test, y_train, y_test, processed_dir)
        
        # ========== STEP 3: Train Hybrid Cascade Classifier ==========
        logger.logger.info("\n" + "=" * 70)
        logger.logger.info("STEP 3: TRAINING HYBRID CASCADE CLASSIFIER")
        logger.logger.info("=" * 70)
        
        # Create validation split
        val_split = config['hybrid']['validation_split']
        split_idx = int((1 - val_split) * len(X_train))
        X_train_split = X_train[:split_idx]
        y_train_split = y_train[:split_idx]
        X_val = X_train[split_idx:]
        y_val = y_train[split_idx:]
        
        logger.logger.info(f"Training split: {len(X_train_split)} samples")
        logger.logger.info(f"Validation split: {len(X_val)} samples")
        
        # Initialize classifier
        classifier = HybridCascadeClassifier(
            # Classical parameters
            uncertainty_threshold=config['classical']['uncertainty_threshold'],
            n_estimators=config['classical']['n_estimators'],
            rf_max_depth=config['classical']['max_depth'],
            
            # Autoencoder parameters
            latent_dim=config['autoencoder']['latent_dim'],
            ae_hidden_dims=config['autoencoder']['hidden_dims'],
            ae_epochs=config['autoencoder']['epochs'],
            ae_lr=config['autoencoder']['learning_rate'],
            
            # Quantum parameters
            n_qubits=config['quantum']['n_qubits'],
            feature_map=config['quantum']['feature_map'],
            qkernel_reps=config['quantum']['reps'],
            qkernel_entanglement=config['quantum']['entanglement'],
            
            # SVM parameters
            svm_C=config['quantum']['svm_C'],
            
            # System parameters
            use_quantum=config['hybrid']['use_quantum'],
            use_kernel_cache=config['quantum']['use_kernel_cache'],
            device=config['autoencoder']['device'],
            verbose=config['hybrid']['verbose']
        )
        
        # Train
        classifier.fit(X_train_split, y_train_split, X_val, y_val)
        
        # Log training times
        for component, duration in classifier.training_time.items():
            logger.log_training_time(component, duration)
        
        # Log cascade stats
        cascade_tracker.update(
            'train',
            classifier.cascade_stats.get('n_train_easy', 0),
            classifier.cascade_stats.get('n_train_hard', 0)
        )
        logger.log_cascade_stats(
            'train',
            classifier.cascade_stats.get('n_train_easy', 0),
            classifier.cascade_stats.get('n_train_hard', 0),
            classifier.cascade_filter.stats.get('easy_accuracy', None)
        )
        
        # ========== STEP 4: Evaluate on Test Set ==========
        logger.logger.info("\n" + "=" * 70)
        logger.logger.info("STEP 4: EVALUATION ON TEST SET")
        logger.logger.info("=" * 70)
        
        results = classifier.evaluate(X_test, y_test)
        
        # Log cascade stats
        cascade_tracker.update(
            'test',
            results['n_easy'],
            results['n_hard']
        )
        logger.log_cascade_stats(
            'test',
            results['n_easy'],
            results['n_hard']
        )
        
        # Log evaluation metrics
        logger.log_evaluation_metrics('test', results)
        
        # Compute time savings
        classical_time = 0.1  # ms per sample (estimate)
        quantum_time = 10.0   # ms per sample (estimate)
        savings = cascade_tracker.compute_time_savings(classical_time, quantum_time)
        logger.logger.info(f"\nEstimated time savings: {savings:.1f}%")
        
        # ========== STEP 5: Save Models and Results ==========
        logger.logger.info("\n" + "=" * 70)
        logger.logger.info("STEP 5: SAVING MODELS AND RESULTS")
        logger.logger.info("=" * 70)
        
        if config['hybrid']['save_model']:
            model_dir = config['data']['model_dir']
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_path = os.path.join(model_dir, f"{experiment_name}_{timestamp}")
            
            classifier.save_model(model_path)
            logger.logger.info(f"Models saved to {model_path}")
        
        # Save results
        results_dir = config['data']['results_dir']
        os.makedirs(results_dir, exist_ok=True)
        
        results_file = os.path.join(
            results_dir,
            f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_results.txt"
        )
        
        with open(results_file, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write(f"Experiment: {experiment_name}\n")
            f.write("=" * 70 + "\n\n")
            f.write("RESULTS SUMMARY\n")
            f.write("-" * 70 + "\n")
            f.write(f"Accuracy:  {results['accuracy']:.4f}\n")
            f.write(f"F1-Score:  {results['f1_score']:.4f}\n")
            f.write(f"Cascade Efficiency: {results['cascade_efficiency']:.1f}%\n")
            f.write(f"Easy Samples: {results['n_easy']}\n")
            f.write(f"Hard Samples: {results['n_hard']}\n")
            f.write(f"Inference Time: {results['inference_time']:.2f}s\n")
            f.write("\nConfusion Matrix:\n")
            f.write(str(results['confusion_matrix']) + "\n")
        
        logger.logger.info(f"Results saved to {results_file}")
        
        # Final summary
        logger.logger.info("\n" + "=" * 70)
        logger.logger.info("EXPERIMENT COMPLETED SUCCESSFULLY")
        logger.logger.info("=" * 70)
        logger.log_model_performance(
            accuracy=results['accuracy'],
            f1_score=results['f1_score'],
            precision=0.0,  # Compute if needed
            recall=0.0,     # Compute if needed
            inference_time=results['inference_time']
        )
        
    except Exception as e:
        logger.log_error("Training failed", e)
        raise
    
    finally:
        # Close logger and save metrics
        logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Hybrid Cascade QSVM for Network Intrusion Detection"
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file (default: config.yaml)'
    )
    
    parser.add_argument(
        '--use-mock-data',
        action='store_true',
        help='Use mock data for testing (overrides config)'
    )
    
    parser.add_argument(
        '--no-quantum',
        action='store_true',
        help='Disable quantum components (use classical SVM for hard samples)'
    )
    
    parser.add_argument(
        '--name',
        type=str,
        default=None,
        help='Experiment name (overrides config)'
    )
    
    args = parser.parse_args()
    
    # Run main workflow
    main(args)
