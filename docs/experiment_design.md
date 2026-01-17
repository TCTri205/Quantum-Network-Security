# Experiment Design (V2)

## 1. Objectives
- Validate if Quantum Kernels provide a decision boundary advantage over Classical SVM (RBF) in the highly compressed 4-dimensional space.
- Verify if Autoencoder (Non-linear) reduction outperforms PCA (Linear) reduction for QSVM.

## 2. Metrics
- **Primary:** F1-Score (Macro) and Detection Rate (Recall for Attack class).
- **Secondary:** Accuracy, Training Time, Inference Time.
- **Quantum specific:** Kernel Matrix Alignment Score.

## 3. Ablation Studies
### Study A: Dimensionality Reduction Comparison
- **Control:** 20 features $\to$ PCA $\to$ 4 features $\to$ QSVM.
- **Test:** 20 features $\to$ Autoencoder $\to$ 4 features $\to$ QSVM.
- **Hypothesis:** Autoencoder will yield >5% higher F1-score due to non-linear preservation.

### Study B: Classical vs Quantum Kernel
- **Control:** Autoencoder(4) $\to$ Classical SVM (RBF Kernel).
- **Test:** Autoencoder(4) $\to$ QSVM (ZZFeatureMap/QKA).
- **Hypothesis:** QSVM should match or slightly exceed Classical SVM in specific attack types (U2R, R2L) where data is sparse and complex.

## 4. Data Split
- **Training:** 5 Subsets of 2000 samples (Bagging).
- **Testing:** Full NSL-KDD Test+ set (~22k samples).
- **Validation:** 20% of Training set for Hyperparameter tuning.

## 5. Hyperparameters
- **Autoencoder:** Learning Rate (0.001), Epochs (50), Batch Size (64).
- **SVM:** C (0.1, 1, 10, 100), Gamma (Scale, Auto).
- **Quantum:** Reps (1, 2), Entanglement (Linear, Full).
