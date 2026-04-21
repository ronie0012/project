"""
Autoencoder Model (Deep Learning)
Unsupervised anomaly detection using a symmetric autoencoder built with PyTorch.
Trained on normal data; high reconstruction error indicates anomaly (pump event).
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class Autoencoder(nn.Module):
    """
    Symmetric Autoencoder for anomaly detection.
    Architecture: input_dim → 64 → 32 → 16 → encoding_dim → 16 → 32 → 64 → input_dim
    """
    
    def __init__(self, input_dim, encoding_dim=8):
        super(Autoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, encoding_dim),
            nn.ReLU(),
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, input_dim),
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


def train_autoencoder(X_train_normal, epochs=100, batch_size=256, validation_split=0.15, lr=0.001):
    """
    Train the autoencoder on NORMAL data only.
    
    Args:
        X_train_normal: Training features containing only NORMAL (non-pump) samples
        epochs: Number of training epochs
        batch_size: Batch size
        validation_split: Fraction of data for validation
        lr: Learning rate
    
    Returns:
        Trained model, fitted scaler, training history dict
    """
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train_normal)
    
    input_dim = X_scaled.shape[1]
    
    # Split into train/validation
    n_val = int(len(X_scaled) * validation_split)
    indices = np.random.RandomState(42).permutation(len(X_scaled))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    
    X_tr = torch.FloatTensor(X_scaled[train_indices])
    X_val = torch.FloatTensor(X_scaled[val_indices])
    
    train_dataset = TensorDataset(X_tr, X_tr)
    val_dataset = TensorDataset(X_val, X_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Build model
    device = torch.device('cpu')
    model = Autoencoder(input_dim).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
    )
    criterion = nn.MSELoss()
    
    # Training loop
    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_x)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        
        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                output = model(batch_x)
                loss = criterion(output, batch_x)
                val_losses.append(loss.item())
        
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        
        scheduler.step(avg_val_loss)
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= 10:
                break
    
    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
    
    final_epoch = len(history['train_loss'])
    print(f"    Training completed at epoch {final_epoch}, best val_loss: {best_val_loss:.6f}")
    
    return model, scaler, history


def compute_reconstruction_error(model, scaler, X):
    """
    Compute reconstruction error (MSE) for each sample.
    
    Args:
        model: Trained autoencoder
        scaler: Fitted StandardScaler
        X: Features to compute error for
    
    Returns:
        Array of reconstruction errors (per sample)
    """
    model.eval()
    X_scaled = scaler.transform(X)
    X_tensor = torch.FloatTensor(X_scaled)
    
    with torch.no_grad():
        X_reconstructed = model(X_tensor).numpy()
    
    mse = np.mean(np.square(X_scaled - X_reconstructed), axis=1)
    return mse


def predict_autoencoder(model, scaler, X, threshold=None):
    """
    Predict anomalies based on reconstruction error.
    
    Args:
        model: Trained autoencoder
        scaler: Fitted StandardScaler
        X: Features to predict on
        threshold: Reconstruction error threshold for anomaly classification.
                   If None, uses mean + 2*std of reconstruction errors.
    
    Returns:
        predictions: Binary array (0=Normal, 1=Anomaly/Pump)
        scores: Normalized anomaly scores [0, 1]
        threshold: The threshold used
    """
    reconstruction_errors = compute_reconstruction_error(model, scaler, X)
    
    # Set threshold if not provided
    if threshold is None:
        threshold = np.mean(reconstruction_errors) + 2 * np.std(reconstruction_errors)
    
    predictions = (reconstruction_errors > threshold).astype(int)
    
    # Normalize scores to [0, 1]
    scores = (reconstruction_errors - reconstruction_errors.min()) / \
             (reconstruction_errors.max() - reconstruction_errors.min() + 1e-8)
    
    return predictions, scores, threshold


def save_model(model, scaler, output_dir='models'):
    """Save the trained model and scaler."""
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, 'autoencoder_model.pth'))
    # Save model config for reconstruction
    joblib.dump({
        'input_dim': model.encoder[0].in_features,
        'encoding_dim': model.encoder[-2].out_features,
    }, os.path.join(output_dir, 'autoencoder_config.pkl'))
    joblib.dump(scaler, os.path.join(output_dir, 'autoencoder_scaler.pkl'))
    print("  Autoencoder model saved.")


def load_model(model_dir='models'):
    """Load a previously saved model and scaler."""
    config = joblib.load(os.path.join(model_dir, 'autoencoder_config.pkl'))
    model = Autoencoder(config['input_dim'], config['encoding_dim'])
    model.load_state_dict(torch.load(os.path.join(model_dir, 'autoencoder_model.pth'),
                                      weights_only=True))
    model.eval()
    scaler = joblib.load(os.path.join(model_dir, 'autoencoder_scaler.pkl'))
    return model, scaler
