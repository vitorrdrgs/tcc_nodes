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


def train_neural_ode(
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
    loss_fn: Optional[nn.Module] = None,
    val_freq: int = 10,
    patience: Optional[int] = None,
) -> Dict[str, Iterable[float]]:
    """Train a neural ODE model on given trajectories.

    Parameters
    ----------
    model : nn.Module
        Neural network representing the vector field. It must accept
        arguments (t, y) and return time derivatives of y.
    train_data : ndarray, shape (T, N, D)
        Training trajectories. T is the number of time steps, N the
        number of trajectories and D the state dimension.
    val_data : ndarray or None
        Optional validation trajectories. If provided, the function
        computes validation loss periodically to monitor overfitting.
    t : ndarray, shape (T,)
        One-dimensional array of time points shared across all trajectories.
    num_epochs : int
        Number of epochs (full passes over the training set). Each epoch
        samples mini-batches randomly.
    batch_size : int
        Number of trajectories included in each mini-batch.
    lr : float
        Learning rate for the Adam optimizer.
    solver : str
        Integration method passed to torchdiffeq.odeint (e.g. 'dopri5',
        'rk4', 'adams').
    adjoint : bool
        Whether to use the adjoint sensitivity method for backpropagation.
    device : torch.device or None
        Device to run the computations on. Defaults to CPU; if GPU is
        available and desired, pass torch.device('cuda').
    loss_fn : callable or None
        Loss function applied to predicted and target trajectories. If
        None, defaults to mean squared error (MSE).
    val_freq : int
        Frequency (in epochs) with which to compute validation loss.
    patience : int or None
        If provided, enables early stopping. Training stops if the
        validation loss does not improve for patience evaluations.

    Returns
    -------
    history : dict
        Dictionary containing lists of training losses (and validation
        losses if applicable) recorded during training.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)
    solver_fn = select_solver(adjoint)
    if loss_fn is None:
        # Use mean squared error over time, batch and state dimensions
        def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return torch.mean((pred - target) ** 2)
        loss_fn = mse_loss

    # Convert numpy arrays to torch tensors once to avoid repeated conversion
    t_tensor = torch.tensor(t, dtype=torch.float32, device=device)
    train_tensor = torch.tensor(train_data, dtype=torch.float32, device=device)
    val_tensor = None
    if val_data is not None:
        val_tensor = torch.tensor(val_data, dtype=torch.float32, device=device)

    n_time, n_traj, state_dim = train_data.shape
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {
        'train_loss': [],
    }
    if val_tensor is not None:
        history['val_loss'] = []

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
        # Sample mini-batches uniformly from the set of trajectories
        idx = np.random.permutation(n_traj)
        # Partition into batches
        batches = [idx[i:i + batch_size] for i in range(0, n_traj, batch_size)]
        epoch_loss = 0.0
        total_samples = 0
        for batch_indices in batches:
            batch_indices = np.asarray(batch_indices)
            batch_size_actual = len(batch_indices)
            # y0: initial state for each trajectory in the batch
            y0_batch = train_tensor[0, batch_indices, :]  # shape (batch_size, D)
            target_traj = train_tensor[:, batch_indices, :]  # shape (T, batch_size, D)

            optimizer.zero_grad()
            pred_traj = solver_fn(
                model, y0_batch, t_tensor, method=solver
            )  # (T, batch_size, D)
            loss = loss_fn(pred_traj, target_traj)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_size_actual
            total_samples += batch_size_actual

        avg_train_loss = epoch_loss / total_samples
        history['train_loss'].append(avg_train_loss)

        # Compute validation loss periodically
        if val_tensor is not None and (epoch % val_freq == 0 or epoch == num_epochs):
            model.eval()
            with torch.no_grad():
                # Evaluate all validation trajectories in one batch (if fits in memory)
                y0_val = val_tensor[0, :, :]
                pred_val = solver_fn(model, y0_val, t_tensor, method=solver)
                val_loss = loss_fn(pred_val, val_tensor)
                val_loss_item = val_loss.item()
                history['val_loss'].append(val_loss_item)

                # Early stopping logic
                if val_loss_item < best_val_loss:
                    best_val_loss = val_loss_item
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if patience is not None and epochs_without_improvement >= patience:
                        # Stop training early
                        # Colocar um aviso que ele parou por early stopping
                        break

    print()

    return history
