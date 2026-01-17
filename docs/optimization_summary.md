# Optimization Summary (V3 - Hybrid Cascade & Supervised Learning)

## 1. Feature Engineering & Encoding
- **Domain Features:** `packet_rate`, `byte_rate`, `error_rate`.
- **Encoding:**
    - Low Cardinality: `OneHotEncoder`.
    - High Cardinality (Service): `TargetEncoder`.
    - **Scaling:** `MinMaxScaler` $[0, 2\pi]$.

## 2. Advanced Dimensionality Reduction: Supervised Autoencoder
*Problem: Standard Autoencoders optimize for reconstruction, often mixing classes in the latent space.*
*Solution: Force the latent space to be discriminative.*

- **Model:** **Supervised Autoencoder (SAE)**.
- **Architecture:**
    - **Encoder:** Input($\sim$20) $\to$ Dense(12) $\to$ **Bottleneck(4)**.
    - **Decoder:** Bottleneck(4) $\to$ Dense(12) $\to$ Output($\sim$20).
    - **Auxiliary Classifier:** Bottleneck(4) $\to$ Dense(2) (Softmax).
- **Loss Function:** $L_{Total} = L_{MSE} (Reconstruction) + \beta \cdot L_{CrossEntropy} (Classification)$.
- **Result:** The 4 latent features are guaranteed to contain class-separation information.

## 3. System Architecture: The "Cascade" Strategy
*Problem: Quantum Compute is expensive ($O(N^2)$). Don't waste it on "easy" data.*
*Solution: A 2-stage Hybrid Filter.*

- **Stage 1: Classical Filter (High Recall)**
    - Model: Random Forest or Classical SVM (Linear).
    - Task: Classify the "Easy" Normal and "Obvious" Attacks.
    - Output:
        - if Confidence > Threshold: Output prediction.
        - if Confidence < Threshold (Uncertain): **Pass to Stage 2**.
- **Stage 2: Quantum Classifier (High Precision)**
    - Model: QSVM (4 Qubits) with Quantum Kernel Alignment.
    - Input: The "Hard" samples from Stage 1 (compressed to 4 dims by SAE).
    - Task: Disentangle complex decision boundaries that Classical failed to resolve.

## 4. Quantum Strategy (4 Qubits)
- **Feature Map:** Trainable ZZFeatureMap (QKA).
- **Backup Strategy:** **Data Re-uploading**.
    - If 4 dimensions are insufficient, use re-uploading to map 8 dimensions into 4 qubits (2 layers of encoding).
- **Kernel:** `TrainableFidelityQuantumKernel`.
- **Backend:** `statevector_simulator`.

## 5. Experiment Workflow (Revised)
1.  **Pre-processing:** Clean -> Encode -> SelectKBest(20).
2.  **Training SAE:** Train the Supervised Autoencoder. Extract the Encoder.
3.  **Cascade Training:**
    - Train Classical RF on full data.
    - Identify "Hard" samples (wrong predictions or low confidence).
    - Train QSVM *only* on the Hard samples (using SAE-4 encoded features).
4.  **Evaluation:**
    - Measure `Recall` improvement on U2R/R2L classes compared to pure Classical model.
