"""Dynamic systems used in Neural ODE experiments.

This module defines the ordinary differential equations (ODEs) that will be
approximated with Neural ODEs. Each function returns the time derivative of
the state vector for the corresponding system. The implementations here
mirror the canonical forms of the equations and are used both for data
generation via ``scipy.integrate.solve_ivp`` and as reference when
evaluating learned models.

Functions
---------
lotka_volterra : Lotka–Volterra (predator–prey) model.
van_der_pol    : Van der Pol oscillator.
"""

from typing import Tuple
import numpy as np

def lotka_volterra(t: float, state: np.ndarray,
                   alpha: float = 2.0/3.0,
                   beta: float = 4.0/3.0,
                   delta: float = 1.0,
                   gamma: float = 1.0) -> np.ndarray:
    """Compute the right‑hand side of the Lotka–Volterra equations.

    The Lotka–Volterra system models predator–prey interactions and is given by

    .. math::
        \dot{x} = \alpha x - \beta x y\\
        \dot{y} = \delta x y - \gamma y

    Parameters
    ----------
    t : float
        Current time (unused because the system is autonomous, but kept
        for compatibility with ``solve_ivp``).
    state : ndarray, shape (2,)
        Current state of the system ``[x, y]``.
    alpha, beta, delta, gamma : float, optional
        Parameters of the model. Default values correspond to a classical
        example exhibiting oscillatory dynamics.

    Returns
    -------
    ndarray, shape (2,)
        Time derivative ``[dx/dt, dy/dt]`` at the given state.
    """
    x, y = state
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return np.array([dxdt, dydt], dtype=float)


def van_der_pol(t: float, state: np.ndarray, mu: float = 1.0) -> np.ndarray:
    """Compute the right‑hand side of the Van der Pol oscillator.

    The Van der Pol equation describes a non‑linear oscillator with
    non‑conservative damping:

    .. math::
        \dot{x} = y\\
        \dot{y} = \mu\,(1 - x^2)\,y - x

    For ``mu > 0`` the system exhibits limit cycle behaviour. When ``mu`` is
    small the oscillations are nearly sinusoidal; for large ``mu`` the system
    becomes stiff.

    Parameters
    ----------
    t : float
        Current time (unused because the system is autonomous).
    state : ndarray, shape (2,)
        Current state ``[x, y]``.
    mu : float, optional
        Non‑linearity parameter. ``mu = 0`` reduces to the harmonic
        oscillator, while increasing ``mu`` increases the non‑linearity.

    Returns
    -------
    ndarray, shape (2,)
        Time derivative ``[dx/dt, dy/dt]``.
    """
    x, y = state
    dxdt = y
    dydt = mu * (1.0 - x**2) * y - x
    return np.array([dxdt, dydt], dtype=float)
