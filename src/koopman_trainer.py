"""Training utilities for Neural ODE models.

This module implements functions to train a Neural ODE on a set of
trajectories generated from a dynamical system. The core idea is to
optimize the parameters of a neural network representing the vector
field so that its flow matches the observed trajectories. The
implementation uses the torchdiffeq library to perform the
integration during training.

The training loop supports mini-batching over different initial
conditions, validation monitoring and optional early stopping. It is
written to be simple and adaptable for experimentation.
"""

from __future__ import annotations
from typing import Dict, Iterable, Optional, Tuple

import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    # torchdiffeq is an optional dependency; import lazily
    from torchdiffeq import odeint, odeint_adjoint  # type: ignore
except ImportError as e:
    raise ImportError(
        "torchdiffeq is required for training Neural ODEs.\n"
        "Install it via `pip install torchdiffeq`."
    ) from e


def select_solver(adjoint: bool) -> callable:
    """Return the ODE solver function based on whether the adjoint method is used."""
    return odeint_adjoint if adjoint else odeint


def train_koopman_node(
    model: nn.Module,
    train_data: np.ndarray,
    val_data: Optional[np.ndarray],
    t: np.ndarray,
    num_epochs: int = 1000,
    batch_size: int = 8,
    lr: float = 1e-3,
    solver: str = 'dopri5',
    adjoint: bool = False,
    device: Optional[torch.device] = None,
    val_freq: int = 10,
    patience: Optional[int] = None,
    alpha: float = 1.0, # Peso da loss de predição
    beta: float = 1.0,  # Peso da loss de reconstrução
    gamma: float = 1.0, # Peso da loss de linearidade
) -> Dict[str, Iterable[float]]:
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)
    solver_fn = select_solver(adjoint)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    mse_loss = nn.MSELoss()

    t_tensor = torch.tensor(t, dtype=torch.float32, device=device)
    train_tensor = torch.tensor(train_data, dtype=torch.float32, device=device)
    val_tensor = None
    if val_data is not None:
        val_tensor = torch.tensor(val_data, dtype=torch.float32, device=device)

    n_time, n_traj, state_dim = train_data.shape
    history = {'train_loss': [], 'val_loss': []}

    best_val_loss = float('inf')
    epochs_without_improvement = 0
    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        elapsed = time.time() - start_time
        progress = epoch / num_epochs

        if progress > 0:
            estimated_total = elapsed / progress
            remaining = estimated_total - elapsed
        else:
            remaining = 0

        print(
            f"\rEpoch {epoch}/{num_epochs} "
            f"({progress*100:.2f}%) | "
            f"Elapsed: {elapsed:.1f}s | "
            f"ETA: {remaining:.1f}s",
            end=""
        )
        
        model.train()
        idx = np.random.permutation(n_traj)
        batches = [idx[i:i + batch_size] for i in range(0, n_traj, batch_size)]
        epoch_loss = 0.0
        total_samples = 0

        for batch_indices in batches:
            batch_indices = np.asarray(batch_indices)
            batch_size_actual = len(batch_indices)
            
            y0_batch = train_tensor[0, batch_indices, :]  # (batch_size, D)
            target_traj = train_tensor[:, batch_indices, :]  # (T, batch_size, D)

            optimizer.zero_grad()
            
            # Fluxo de Koopman
            # Projeta a condição inicial e a trajetória inteira no espaço latente
            z0_batch = model.encoder(y0_batch)
            z_target_traj = model.encoder(target_traj) 
            
            # Integração no espaço latente (Aqui passamos model.dynamics)
            z_pred_traj = solver_fn(model.dynamics, z0_batch, t_tensor, method=solver)
            
            # Decodifica de volta para o espaço original
            y_pred_traj = model.decoder(z_pred_traj)
            y_recon_traj = model.decoder(z_target_traj)

            loss_pred = mse_loss(y_pred_traj, target_traj)
            loss_recon = mse_loss(y_recon_traj, target_traj)
            loss_lin = mse_loss(z_pred_traj, z_target_traj)

            loss = (alpha * loss_pred) + (beta * loss_recon) + (gamma * loss_lin)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * batch_size_actual
            total_samples += batch_size_actual

        history['train_loss'].append(epoch_loss / total_samples)

        if val_tensor is not None and (epoch % val_freq == 0 or epoch == num_epochs):
            model.eval()
            with torch.no_grad():
                y0_val = val_tensor[0, :, :]
                z0_val = model.encoder(y0_val)
                z_pred_val = solver_fn(model.dynamics, z0_val, t_tensor, method=solver)
                y_pred_val = model.decoder(z_pred_val)
                
                val_loss = mse_loss(y_pred_val, val_tensor).item()
                history['val_loss'].append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if patience is not None and epochs_without_improvement >= patience:
                        print("\n[Early Stopping] Treinamento interrompido.")
                        break

    return history
