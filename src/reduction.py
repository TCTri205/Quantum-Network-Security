"""
Dimensionality Reduction Module using Supervised Autoencoder

This module implements a Supervised Autoencoder for non-linear dimensionality
reduction from 20 features to 4 latent features (for 4 qubits).

The Supervised Autoencoder has dual objectives:
1. Reconstruction Loss: Preserve information in the latent space
2. Classification Loss: Ensure latent features are discriminative for attack detection

Reference: System Design V3 - Hybrid Cascade Architecture
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Tuple, Optional
from tqdm import tqdm


class SupervisedAutoencoder(nn.Module):
    """
    Dual-head Autoencoder with Reconstruction and Classification objectives.
    
    Architecture:
        Encoder: 20 -> 16 -> 8 -> 4 (Latent)
        Decoder: 4 -> 8 -> 16 -> 20 (Reconstruction)
        Classifier: 4 -> 2 -> 1 (Binary Classification)
    """
    
    def __init__(self, input_dim: int = 20, latent_dim: int = 4, hidden_dims: list = None):
        """
        Args:
            input_dim: Number of input features (default 20 from SelectKBest)
            latent_dim: Number of latent dimensions (default 4 for 4 qubits)
            hidden_dims: List of hidden layer dimensions (default [16, 8])
        """
        super(SupervisedAutoencoder, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims if hidden_dims else [16, 8]
        
        # Encoder: 20 -> 16 -> 8 -> 4
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in self.hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        # Final layer to latent space
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        encoder_layers.append(nn.ReLU())  # Keep latent space positive for quantum encoding
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder: 4 -> 8 -> 16 -> 20
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(self.hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        # Final layer to reconstruct input
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        decoder_layers.append(nn.Sigmoid())  # Output in [0, 1] range (or use tanh for [-1, 1])
        
        self.decoder = nn.Sequential(*decoder_layers)
        
        # Classifier Head: 4 -> 2 -> 1
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(2, 1),
            nn.Sigmoid()  # Binary classification
        )
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent space."""
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to reconstruction."""
        return self.decoder(z)
    
    def classify(self, z: torch.Tensor) -> torch.Tensor:
        """Classify from latent representation."""
        return self.classifier(z)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through encoder, decoder, and classifier.
        
        Returns:
            (latent, reconstruction, classification_logits)
        """
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        classification = self.classify(latent)
        return latent, reconstruction, classification


class SupervisedAutoencoderTrainer:
    """
    Trainer for Supervised Autoencoder with dual loss objectives.
    """
    
    def __init__(
        self,
        model: SupervisedAutoencoder,
        learning_rate: float = 0.001,
        reconstruction_weight: float = 0.7,
        classification_weight: float = 0.3,
        device: str = 'cpu'
    ):
        """
        Args:
            model: SupervisedAutoencoder model
            learning_rate: Learning rate for optimizer
            reconstruction_weight: Weight for reconstruction loss (alpha)
            classification_weight: Weight for classification loss (beta)
            device: 'cpu' or 'cuda'
        """
        self.model = model.to(device)
        self.device = device
        self.reconstruction_weight = reconstruction_weight
        self.classification_weight = classification_weight
        
        # Optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        
        # Loss functions
        self.reconstruction_loss_fn = nn.MSELoss()
        self.classification_loss_fn = nn.BCELoss()
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_recon_loss': [],
            'train_class_loss': [],
            'val_recon_loss': [],
            'val_class_loss': []
        }
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        total_recon_loss = 0
        total_class_loss = 0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device).float().unsqueeze(1)
            
            # Forward pass
            latent, reconstruction, classification = self.model(batch_X)
            
            # Compute losses
            recon_loss = self.reconstruction_loss_fn(reconstruction, batch_X)
            class_loss = self.classification_loss_fn(classification, batch_y)
            
            # Combined loss
            loss = (self.reconstruction_weight * recon_loss + 
                   self.classification_weight * class_loss)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Accumulate losses
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_class_loss += class_loss.item()
        
        n_batches = len(train_loader)
        return total_loss / n_batches, total_recon_loss / n_batches, total_class_loss / n_batches
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        total_recon_loss = 0
        total_class_loss = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device).float().unsqueeze(1)
                
                # Forward pass
                latent, reconstruction, classification = self.model(batch_X)
                
                # Compute losses
                recon_loss = self.reconstruction_loss_fn(reconstruction, batch_X)
                class_loss = self.classification_loss_fn(classification, batch_y)
                
                # Combined loss
                loss = (self.reconstruction_weight * recon_loss + 
                       self.classification_weight * class_loss)
                
                # Accumulate losses
                total_loss += loss.item()
                total_recon_loss += recon_loss.item()
                total_class_loss += class_loss.item()
        
        n_batches = len(val_loader)
        return total_loss / n_batches, total_recon_loss / n_batches, total_class_loss / n_batches
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        batch_size: int = 64,
        verbose: bool = True
    ):
        """
        Train the autoencoder.
        
        Args:
            X_train: Training features (N, 20)
            y_train: Training labels (N,)
            X_val: Validation features (M, 20)
            y_val: Validation labels (M,)
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: If True, show progress bar
        """
        # Normalize input to [0, pi] for quantum compatibility
        X_train_norm = self._normalize_to_pi(X_train)
        X_val_norm = self._normalize_to_pi(X_val)
        
        # Create datasets
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_norm),
            torch.LongTensor(y_train)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val_norm),
            torch.LongTensor(y_val)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Training loop
        pbar = tqdm(range(epochs), desc="Training Autoencoder") if verbose else range(epochs)
        
        for epoch in pbar:
            train_loss, train_recon, train_class = self.train_epoch(train_loader)
            val_loss, val_recon, val_class = self.validate(val_loader)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_recon_loss'].append(train_recon)
            self.history['train_class_loss'].append(train_class)
            self.history['val_recon_loss'].append(val_recon)
            self.history['val_class_loss'].append(val_class)
            
            if verbose:
                pbar.set_postfix({
                    'train_loss': f'{train_loss:.4f}',
                    'val_loss': f'{val_loss:.4f}',
                    'recon': f'{val_recon:.4f}',
                    'class': f'{val_class:.4f}'
                })
        
        print(f"\nTraining completed! Best val_loss: {min(self.history['val_loss']):.4f}")
    
    def _normalize_to_pi(self, X: np.ndarray) -> np.ndarray:
        """Normalize data to [0, pi] range for quantum encoding."""
        # Assuming input is already in [0, pi] from preprocessing
        # If not, apply min-max scaling
        X_min = X.min(axis=0)
        X_max = X.max(axis=0)
        X_range = X_max - X_min
        X_range[X_range == 0] = 1  # Avoid division by zero
        return np.pi * (X - X_min) / X_range


class LatentTransformer:
    """
    Utility class to transform data using a trained Autoencoder.
    """
    
    def __init__(self, model: SupervisedAutoencoder, device: str = 'cpu'):
        """
        Args:
            model: Trained SupervisedAutoencoder
            device: 'cpu' or 'cuda'
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def transform(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """
        Transform data to latent space.
        
        Args:
            X: Input features (N, 20)
            batch_size: Batch size for inference
            
        Returns:
            Latent representations (N, 4)
        """
        dataset = TensorDataset(torch.FloatTensor(X))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        latent_representations = []
        
        with torch.no_grad():
            for (batch_X,) in loader:
                batch_X = batch_X.to(self.device)
                latent = self.model.encode(batch_X)
                latent_representations.append(latent.cpu().numpy())
        
        return np.vstack(latent_representations)
    
    def save_model(self, path: str):
        """Save the trained model."""
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a trained model."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()
        print(f"Model loaded from {path}")


if __name__ == "__main__":
    # Example usage
    print("Supervised Autoencoder Module")
    print("=" * 50)
    
    # Create mock data
    np.random.seed(42)
    X_train = np.random.rand(1000, 20) * np.pi
    y_train = np.random.randint(0, 2, 1000)
    X_val = np.random.rand(200, 20) * np.pi
    y_val = np.random.randint(0, 2, 200)
    
    print(f"Mock data shapes: X_train={X_train.shape}, y_train={y_train.shape}")
    
    # Create model
    model = SupervisedAutoencoder(input_dim=20, latent_dim=4)
    print(f"\nModel architecture:\n{model}")
    
    # Train
    trainer = SupervisedAutoencoderTrainer(model, learning_rate=0.001)
    trainer.fit(X_train, y_train, X_val, y_val, epochs=10, batch_size=64, verbose=True)
    
    # Transform
    transformer = LatentTransformer(model)
    X_latent = transformer.transform(X_train[:10])
    print(f"\nLatent representation shape: {X_latent.shape}")
    print(f"Sample latent vectors:\n{X_latent[:3]}")
    
    print("\nAutoencoder module ready!")
