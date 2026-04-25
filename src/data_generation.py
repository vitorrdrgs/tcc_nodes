"""Synthetic data generation for neural ODE experiments.

This module provides utilities to generate trajectories from dynamical
systems defined in :mod:`dynamic_systems`. Trajectories are generated via
SciPy's :func:`~scipy.integrate.solve_ivp` integrator, supporting multiple
initial conditions and returning uniformly sampled time series. It also
includes helper functions to split a collection of trajectories into
training, validation and test sets and to persist/reload datasets.

Example
-------
>>> from dynamic_systems import lotka_volterra
>>> from data_generation import generate_trajectories, split_trajectories
>>> import numpy as np
>>> ics = np.array([[1.0, 1.0], [1.5, 0.8], [0.9, 1.2]])
>>> t, trajs = generate_trajectories(lotka_volterra, (0.0, 20.0), 2000, ics, {})
>>> datasets = split_trajectories(trajs)

Functions
---------
generate_trajectories : Integrate a system from multiple initial conditions.
split_trajectories    : Split trajectories into train/val/test sets.
save_dataset          : Save trajectories and time vector to a file.
load_dataset          : Load previously saved dataset.
"""

from __future__ import annotations
from typing import Callable, Dict, Iterable, Tuple, List, Optional

import numpy as np
from scipy.integrate import solve_ivp


def generate_trajectories(
    system_func: Callable[[float, np.ndarray], np.ndarray],
    t_span: Tuple[float, float],
    n_points: int,
    initial_conditions: np.ndarray,
    params: Optional[Dict[str, float]] = None,
    method: str = "DOP853",
    rtol: float = 1e-13,
    atol: float = 1e-14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate trajectories for a given dynamical system.

    Parameters
    ----------
    system_func : callable
        Function returning the derivative of the state, following the
        signature ``f(t, state, **params)``. If ``params`` is provided, they
        will be passed as keyword arguments.
    t_span : tuple of float
        Interval of integration ``(t_start, t_end)``.
    n_points : int
        Number of time samples to generate (uniformly spaced).
    initial_conditions : ndarray of shape (N, D)
        Array of initial conditions. Each row corresponds to a different
        trajectory. ``D`` is the dimensionality of the state space.
    params : dict, optional
        Additional parameters to pass to ``system_func``.
    method : str, optional
        Name of the integration method used by :func:`solve_ivp`. Defaults
        to ``'RK45'``, which is a good general purpose Runge–Kutta solver.
    rtol, atol : float, optional
        Relative and absolute tolerances for the solver.

    Returns
    -------
    t_eval : ndarray of shape (T,)
        Time points at which the solution was evaluated.
    trajectories : ndarray of shape (T, N, D)
        Array containing the trajectories. The first dimension indexes
        time, the second indexes the trajectory (initial condition), and
        the third indexes the state variables.

    Notes
    -----
    ``solve_ivp`` returns times that are not necessarily uniformly spaced.
    Here we compute the solution on a fine grid defined by ``t_eval`` so
    that all trajectories share the same temporal discretisation. This is
    important when training Neural ODEs because the solver in PyTorch
    expects a common ``t`` tensor for all trajectories.
    """
    if params is None:
        params = {}

    initial_conditions = np.atleast_2d(initial_conditions)
    n_trajectories, state_dim = initial_conditions.shape
    t_eval = np.linspace(t_span[0], t_span[1], n_points)

    trajectories = np.zeros((n_points, n_trajectories, state_dim), dtype=float)

    # Integrate each initial condition
    for idx, y0 in enumerate(initial_conditions):
        # define wrapper to include params
        def func(t: float, y: np.ndarray) -> np.ndarray:
            return system_func(t, y, **params)

        sol = solve_ivp(
            fun=func,
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"Integration failed for initial condition {y0}: {sol.message}")
        trajectories[:, idx, :] = sol.y.T

    return t_eval, trajectories


def split_trajectories(
    trajectories: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    shuffle: bool = True,
    seed: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Split a collection of trajectories into train/validation/test sets.

    Parameters
    ----------
    trajectories : ndarray, shape (T, N, D)
        Collection of trajectories as returned by :func:`generate_trajectories`.
    train_ratio : float
        Fraction of trajectories assigned to the training set.
    val_ratio : float
        Fraction of trajectories assigned to the validation set. The test
        fraction is ``1 - train_ratio - val_ratio``.
    shuffle : bool, optional
        If True (default), shuffle the order of trajectories before
        splitting. Shuffling helps remove bias from the order in which
        initial conditions were provided.
    seed : int or None, optional
        Seed for the random number generator used when shuffling.

    Returns
    -------
    dict
        A dictionary with keys ``'train'``, ``'val'`` and ``'test'`` whose
        values are arrays of shape (T, M, D) containing the trajectories in
        each split. ``M`` varies depending on the number of trajectories
        assigned to each set.
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    T, N, D = trajectories.shape
    indices = np.arange(N)
    if shuffle:
        rng.shuffle(indices)

    n_train = int(train_ratio * N)
    n_val = int(val_ratio * N)
    n_test = N - n_train - n_val

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return {
        'train': trajectories[:, train_idx, :],
        'val': trajectories[:, val_idx, :],
        'test': trajectories[:, test_idx, :],
    }


def save_dataset(path: str, t: np.ndarray, datasets: Dict[str, np.ndarray]) -> None:
    """Save a dataset to disk in NumPy `.npz` format.

    The resulting file contains the time vector ``t`` and one array per
    split. For example, ``datasets['train']`` will be saved under the key
    ``'train'``.

    Parameters
    ----------
    path : str
        File path where the dataset will be stored. The ``.npz`` extension
        will be appended automatically if not provided.
    t : ndarray
        One‑dimensional array of time points.
    datasets : dict
        Dictionary of trajectory arrays keyed by split names (e.g.,
        ``'train'``, ``'val'``, ``'test'``). Each array must have shape
        (T, M, D).
    """
    if not path.endswith('.npz'):
        path = path + '.npz'
    np.savez_compressed(path, t=t, **datasets)


def load_dataset(path: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Load a previously saved dataset from an `.npz` file.

    Parameters
    ----------
    path : str
        Path to the dataset file.

    Returns
    -------
    t : ndarray
        Time vector.
    datasets : dict
        Dictionary mapping split names to trajectory arrays.
    """
    data = np.load(path, allow_pickle=True)
    t = data['t']
    datasets = {key: data[key] for key in data.files if key != 't'}
    return t, datasets
