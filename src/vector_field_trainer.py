"""Training utilities for Vector Field Regression.

This module implements functions to train a Neural Network to directly
approximate a vector field. Unlike standard Neural ODE training, this
does NOT use an ODE solver during the training loop. It formulates the
problem as a standard supervised regression task:
Loss = MSE( f_theta(x, y), F(x, y) )
"""

import time
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

def train_vector_field(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    num_epochs: int = 1000,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
    val_freq: int = 10,
    patience: Optional[int] = None,
) -> Dict[str, Iterable[float]]:
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history = {'train_loss': []}
    if val_loader is not None:
        history['val_loss'] = []

    best_val_loss = float('inf')
    epochs_without_improvement = 0
    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        total_samples = 0

        # O Loop agora itera sobre lotes de estados e suas respectivas derivadas
        for states, real_derivatives in train_loader:
            states = states.to(device)
            real_derivatives = real_derivatives.to(device)

            optimizer.zero_grad()
            
            # O modelo espera f(t, y), passamos t=0 como um dummy
            t_dummy = torch.tensor(0.0, device=device)
            pred_derivatives = model(t_dummy, states)
            
            loss = loss_fn(pred_derivatives, real_derivatives)
            loss.backward()
            optimizer.step()
            
            batch_size = states.size(0)
            epoch_loss += loss.item() * batch_size
            total_samples += batch_size

        avg_train_loss = epoch_loss / total_samples
        history['train_loss'].append(avg_train_loss)

        # Print progress
        elapsed = time.time() - start_time
        if epoch % val_freq == 0 or epoch == 1:
            print(f"Epoch {epoch}/{num_epochs} | Train Loss: {avg_train_loss:.6e} | Elapsed: {elapsed:.1f}s")

        # Validation Logic
        if val_loader is not None and (epoch % val_freq == 0 or epoch == num_epochs):
            model.eval()
            val_loss_sum = 0.0
            val_samples = 0
            with torch.no_grad():
                for states, real_derivatives in val_loader:
                    states = states.to(device)
                    real_derivatives = real_derivatives.to(device)
                    
                    pred_derivatives = model(t_dummy, states)
                    loss = loss_fn(pred_derivatives, real_derivatives)
                    
                    batch_size = states.size(0)
                    val_loss_sum += loss.item() * batch_size
                    val_samples += batch_size
            
            avg_val_loss = val_loss_sum / val_samples
            history['val_loss'].append(avg_val_loss)

            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += val_freq
                if patience is not None and epochs_without_improvement >= patience:
                    print(f"\n[Early Stopping] No improvement for {patience} epochs.")
                    break

    return history