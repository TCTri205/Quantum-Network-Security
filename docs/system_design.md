# System Design & Tech Stack (V3 - Hybrid Cascade)

## 1. Architecture Overview
The system implements a **Hybrid Cascade Architecture**, prioritizing efficiency. It combines the speed of classical ML with the expressiveness of Quantum Kernels.

### Data Flow:
1.  **Raw Data** $\to$ **Preprocessing** (Cleaning, Engineering).
2.  **Encoding** $\to$ **Target Encoding** & **MinMax Scaling**.
3.  **Global Reduction** $\to$ **SelectKBest (20 features)**.
4.  **Stage 1: Classical Filter** (Random Forest)
    -   *Filter:* Classifies ~80-90% of "easy" traffic.
    -   *Residue:* Identifies ~10-20% "hard" samples.
5.  **Stage 2: Quantum Pipeline** (For "Hard" samples only)
    -   **Compression:** **Supervised Autoencoder** (20 $\to$ 4 Latent Features).
    -   **Quantum Encoding:** Mapping 4 Latent Features $\to$ Hilbert Space.
    -   **Classification:** **QSVM** (Quantum Kernel Estimation).
6.  **Final Decision:** Combined logic of Stage 1 & Stage 2.

## 2. Detailed Modules

### A. Data Preprocessor (`src.preprocessing`)
- `NSL_KDD_Loader`: Efficient CSV loading.
- `FeatureEngineer`: Creates `packet_rate`, `srv_diff_host_rate`.
- `HybridEncoder`: Handles OneHot and TargetEncoding safely.

### B. Dimensionality Reducer (`src.reduction`)
- `SupervisedAutoencoder`: PyTorch module with dual heads (Decoder + Classifier).
- `LatentTransformer`: Utility to extract the 4D bottleneck.

### C. Classical Filter (`src.classical`)
- `CascadeFilter`: Wraps a Random Forest. Implements `predict_proba()` to determine "uncertainty".

### D. Quantum Kernel (`src.quantum`)
- `QuantumKernelBuilder`: Manages Qiskit Circuit & Parameters.
- `KernelMatrix`: Computes Gram matrix for the subset of "Hard" samples.

### E. Classifier (`src.classifier`)
- `HybridSystem`: The main class that orchestrates the Cascade (Classical $\to$ Quantum).

## 3. Hardware Constraints & Optimization
- **Platform:** Google Colab.
- **Memory Management:** The Cascade strategy significantly reduces the memory load for the Quantum Kernel (calculating $2000^2$ matrix is trivial compared to $25000^2$).
- **Qubit Utilization:** 4 Qubits (Simulated).

## 4. Tech Stack
- **Core:** Python 3.10
- **Quantum:** Qiskit, Qiskit Machine Learning.
- **Classical ML:** Scikit-learn, Category Encoders.
- **Neural Networks:** PyTorch (for Supervised Autoencoder).
