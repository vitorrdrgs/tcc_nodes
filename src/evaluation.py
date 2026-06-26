"""Evaluation and visualisation utilities for Neural ODE experiments.

This module provides functions to evaluate trained Neural ODE models on
synthetic datasets and to produce plots that compare predicted
trajectories against ground truth. Metrics include mean squared error
(MSE) and relative error per trajectory. Visualisation functions
generate time series, phase portraits and vector field plots.
"""

from __future__ import annotations
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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
        ||pred - target||_2 / ||target||_2.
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
    figsize: Tuple[int, int] = (10, 6)
) -> None:
    
    if labels is None:
        labels = tuple([f'x{i+1}' for i in range(true.shape[1])])

    n_vars = true.shape[1]
    
    fig, axes = plt.subplots(n_vars, 1, figsize=figsize, sharex=True)

    if n_vars == 1:
        axes = [axes]

    color_data = '#009CF3'
    color_pred = '#DF734A'

    for i, ax in enumerate(axes):
        ax.plot(t, true[:, i], color=color_data, linestyle='-', linewidth=2, label='data')
        ax.plot(t, pred[:, i], color=color_pred, linestyle='-', linewidth=2, label='prediction')

        ax.set_ylabel(labels[i])
        
        ax.grid(True, color='#EEEEEE', linestyle='-', linewidth=1)
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#333333')
        ax.spines['bottom'].set_color('#333333')

        if i == 0:
            ax.legend(loc='upper right', frameon=True, edgecolor='black', facecolor='white')

    axes[-1].set_xlabel('t')
    
    plt.tight_layout()
    plt.show()


def plot_phase_portrait(
    true: np.ndarray,
    pred: np.ndarray
) -> None:
    
    if true.shape[1] != 2:
        raise ValueError("Only 2D systems supported")

    plt.figure()
    plt.title('Phase Portrait')
    plt.xlabel('x')
    plt.ylabel('y')

    # Usando o padrão de cores minimalista (verde contínuo e amarelo tracejado)
    plt.plot(true[:, 0], true[:, 1], color='#009CF3', label='True')
    plt.plot(pred[:, 0], pred[:, 1], color='#DF734A', label='Predicted')

    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_vector_field(
    model: torch.nn.Module,
    xrange: Tuple[float, float] = (-2, 2),
    yrange: Tuple[float, float] = (-2, 2),
    n_grid: int = 21,
    device: Optional[torch.device] = None
) -> None:
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)

    plt.figure()
    plt.title('Learned Vector Field')
    plt.xlabel('x')
    plt.ylabel('y')

    # Criando o grid utilizando np.mgrid
    y, x = np.mgrid[yrange[0]:yrange[1]:complex(0, n_grid), xrange[0]:xrange[1]:complex(0, n_grid)]
    grid = np.stack([x.ravel(), y.ravel()], axis=-1)

    with torch.no_grad():
        y0 = torch.tensor(grid, dtype=torch.float32, device=device)
        derivatives = model(torch.tensor(0.0, device=device), y0).cpu().numpy()

    U = derivatives[:, 0]
    V = derivatives[:, 1]

    # Normalizando as setas para deixá-las com tamanho unitário
    mag = np.sqrt(U**2 + V**2)
    mag[mag == 0] = 1.0
    
    U = (U / mag).reshape(n_grid, n_grid)
    V = (V / mag).reshape(n_grid, n_grid)

    # Plotando com color="black"
    plt.streamplot(x, y, U, V, color="black")
    
    plt.xlim(xrange)
    plt.ylim(yrange)
    plt.tight_layout()
    
    plt.show()
