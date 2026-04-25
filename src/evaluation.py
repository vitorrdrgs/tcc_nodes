"""Evaluation and visualisation utilities for Neural ODE experiments.

This module provides functions to evaluate trained Neural ODE models on
synthetic datasets and to produce plots that compare predicted
trajectories against ground truth. Metrics include mean squared error
(MSE) and relative error per trajectory. Visualisation functions
generate time series, phase portraits and vector field plots.

Example
-------
>>> from models import NeuralODEFunc
>>> from trainer import train_neural_ode
>>> from evaluation import evaluate_model, plot_time_series
>>> # After training, evaluate on a test set
>>> metrics = evaluate_model(model, test_data, t)
>>> print(metrics['mse_mean'])
>>> plot_time_series(test_data[:, 0, :], pred[:, 0, :], t)
"""

from __future__ import annotations
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

try:
    from torchdiffeq import odeint, odeint_adjoint  # type: ignore
except ImportError as e:
    raise ImportError(
        "torchdiffeq is required for evaluating Neural ODEs.\n"
        "Install it via `pip install torchdiffeq`."
    ) from e


def select_solver(adjoint: bool) -> callable:
    return odeint_adjoint if adjoint else odeint


def compute_errors(pred: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute MSE and relative error for each trajectory.

    Parameters
    ----------
    pred : ndarray, shape (T, N, D)
        Predicted trajectories.
    target : ndarray, shape (T, N, D)
        Ground truth trajectories.

    Returns
    -------
    mse : ndarray, shape (N,)
        Mean squared error for each trajectory (averaged over time and state).
    rel_error : ndarray, shape (N,)
        Relative L2 error for each trajectory defined as
        ``||pred - target||_2 / ||target||_2``.
    """
    # Compute squared differences and average over time and state dimensions
    sq_diff = (pred - target) ** 2  # shape (T, N, D)
    mse = sq_diff.mean(axis=(0, 2))  # shape (N,)

    # Relative error: L2 norm of difference divided by L2 norm of target
    # Reshape to (T, N, D)
    diff_norm = np.linalg.norm(pred - target, axis=(0, 2))
    target_norm = np.linalg.norm(target, axis=(0, 2))
    # Avoid division by zero
    rel_error = diff_norm / np.maximum(target_norm, 1e-8)
    return mse, rel_error


def evaluate_model(
    model: torch.nn.Module,
    data: np.ndarray,
    t: np.ndarray,
    solver: str = 'dopri5',
    adjoint: bool = False,
    device: Optional[torch.device] = None,
    batch_size: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate a trained Neural ODE on a dataset.

    Parameters
    ----------
    model : nn.Module
        Trained neural network representing the vector field.
    data : ndarray, shape (T, N, D)
        Trajectories to evaluate the model on.
    t : ndarray, shape (T,)
        Time points shared across trajectories.
    solver : str, optional
        Integration method for `torchdiffeq.odeint`.
    adjoint : bool, optional
        Whether to use the adjoint method for the forward pass. Does not
        affect the forward solution but may change memory usage.
    device : torch.device or None
        Device on which to run the model. Defaults to CPU.
    batch_size : int or None
        If provided, processes the data in batches to reduce memory usage.

    Returns
    -------
    metrics : dict
        Dictionary containing mean and standard deviation of MSE and relative
        error across trajectories.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    solver_fn = select_solver(adjoint)
    t_tensor = torch.tensor(t, dtype=torch.float32, device=device)
    data_tensor = torch.tensor(data, dtype=torch.float32, device=device)

    T, N, D = data.shape
    if batch_size is None or batch_size >= N:
        batch_size = N
    # Compute predictions in batches
    preds = np.zeros_like(data)
    with torch.no_grad():
        for i in range(0, N, batch_size):
            idx = slice(i, min(i + batch_size, N))
            y0 = data_tensor[0, idx, :]  # shape (batch_size_i, D)
            pred = solver_fn(model, y0, t_tensor, method=solver)  # (T, batch_size_i, D)
            preds[:, idx, :] = pred.cpu().numpy()
    # Compute errors per trajectory
    mse, rel_error = compute_errors(preds, data)
    metrics = {
        'mse_mean': float(np.mean(mse)),
        'mse_std': float(np.std(mse)),
        'rel_error_mean': float(np.mean(rel_error)),
        'rel_error_std': float(np.std(rel_error)),
    }
    return metrics


def plot_time_series(
    true: np.ndarray,
    pred: np.ndarray,
    t: np.ndarray,
    labels: Optional[Tuple[str, str]] = None,
    figsize: Tuple[int, int] = (12, 6),
    dpi: int = 300
) -> None:

    plt.style.use('seaborn-v0_8-darkgrid')

    if labels is None:
        labels = tuple([f'x{i}' for i in range(true.shape[1])])

    n_vars = true.shape[1]
    fig, axes = plt.subplots(n_vars, 1, figsize=figsize, sharex=True, dpi=dpi)

    if n_vars == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.plot(t, true[:, i], label=f'True {labels[i]}', linewidth=1.5)
        ax.plot(t, pred[:, i], '--', label=f'Pred {labels[i]}', linewidth=1.5, alpha=0.8)

        ax.set_ylabel(labels[i], fontsize=11)
        ax.legend(frameon=True)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel('Time', fontsize=11)

    fig.suptitle('Time Series Comparison', fontsize=14)
    fig.tight_layout()

    plt.show()


def plot_phase_portrait(
    true: np.ndarray,
    pred: np.ndarray,
    figsize: Tuple[int, int] = (6, 6),
    dpi: int = 300
) -> None:

    if true.shape[1] != 2:
        raise ValueError("Only 2D systems supported")

    plt.style.use('seaborn-v0_8-darkgrid')

    plt.figure(figsize=figsize, dpi=dpi)

    plt.plot(true[:, 0], true[:, 1], linewidth=1.5, label='True')
    plt.plot(pred[:, 0], pred[:, 1], '--', linewidth=1.5, label='Predicted', alpha=0.8)

    x0, y0 = true[0, 0], true[0, 1]

    plt.plot(x0, y0, 'ko', markersize=5, label='Initial Point', zorder=5)

    max_dist_x = np.max(np.abs(true[:, 0] - x0))
    max_dist_y = np.max(np.abs(true[:, 1] - y0))

    max_dist = max(max_dist_x, max_dist_y) * 1.10

    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Phase Portrait')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.axis('equal')

    plt.xlim(x0 - max_dist, x0 + max_dist)
    plt.ylim(y0 - max_dist, y0 + max_dist)

    plt.show()


def plot_vector_field(
    model: torch.nn.Module,
    xrange=(-2, 2),
    yrange=(-2, 2),
    n_grid=30,
    figsize=(7, 6),
    dpi=300,
    device=None
):

    plt.style.use('seaborn-v0_8-dark')

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)

    x = np.linspace(*xrange, n_grid)
    y = np.linspace(*yrange, n_grid)
    X, Y = np.meshgrid(x, y)

    grid = np.stack([X.ravel(), Y.ravel()], axis=-1)

    with torch.no_grad():
        y0 = torch.tensor(grid, dtype=torch.float32, device=device)
        derivatives = model(torch.tensor(0.0, device=device), y0).cpu().numpy()

    U = derivatives[:, 0].reshape(n_grid, n_grid)
    V = derivatives[:, 1].reshape(n_grid, n_grid)
    speed = np.sqrt(U**2 + V**2)

    plt.figure(figsize=figsize, dpi=dpi)

    strm = plt.streamplot(
        X, Y, U, V,
        color=speed,
        cmap='viridis',
        density=1.5,
        linewidth=1
    )

    plt.colorbar(strm.lines, label='Speed')

    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Learned Vector Field')

    plt.show()
