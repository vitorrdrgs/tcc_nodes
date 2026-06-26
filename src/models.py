"""Neural network architectures for Neural ODEs.

This module defines neural network classes that can be used as vector
fields in Neural Ordinary Differential Equations. The networks are built
using PyTorch and are designed to be compatible with torchdiffeq's
odeint integrator, whose signature expects a callable
func(t, y) returning the derivative at each point.

Classes
-------
NeuralODEFunc : General MLP used to model the right-hand side of an ODE.
"""

from __future__ import annotations
from typing import Iterable, List, Optional, Union, Callable

import torch
import torch.nn as nn


def _activation_from_string(name: str) -> Callable[[], nn.Module]:
    """Return a PyTorch activation given its name.

    Supported names include 'tanh', 'relu', 'sigmoid', 'elu' and 'leaky_relu'.
    If an unknown name is provided, tanh is used by default.
    """
    name = name.lower()
    if name == 'tanh':
        return nn.Tanh
    if name == 'relu':
        return nn.ReLU
    if name == 'sigmoid':
        return nn.Sigmoid
    if name == 'elu':
        return nn.ELU
    if name == 'leaky_relu':
        return nn.LeakyReLU
    # Default activation
    return nn.Tanh


class NeuralODEFunc(nn.Module):
    """Multi-layer perceptron used as the vector field for Neural ODEs.

    The network takes as input a batch of states y of shape (batch_size,
    state_dim) and outputs their time derivatives of shape (batch_size,
    state_dim). The time t is included for compatibility with
    torchdiffeq.odeint but is ignored by default. If desired, an
    alternative version could concatenate t to y inside
    forward to model time-dependent dynamics.

    Parameters
    ----------
    input_dim : int
        Dimensionality of the state space.
    hidden_dims : iterable of int
        Sizes of hidden layers. At least one value should be provided.
    activation : str
        Name of the activation function applied between layers. See
        _activation_from_string for supported names.
    output_dim : int, optional
        Dimensionality of the output. Defaults to input_dim.
    """

    def __init__(self,
                 input_dim: int = 2,
                 hidden_dims: Iterable[int] = (64, 64),
                 activation: str = 'tanh',
                 output_dim: Optional[int] = None) -> None:
        super().__init__()
        if output_dim is None:
            output_dim = input_dim

        layers: List[nn.Module] = []
        prev_dim = input_dim
        activation_cls = _activation_from_string(activation)
        # Deixar possivel para adicionar outro tipo de camada
        # nao apenas camadas lineares (nao precisa ser MLP)

        # Tambem podemos deixar camadas diferentes com funcoes de
        # ativacao diferentes (receber uma lista??)
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(activation_cls())
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

        # Weight initialisation: small random values help training stability
        # Comentar essa parte na apresentação
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute the time derivative at state y.

        Parameters
        ----------
        t : torch.Tensor
            Current time (ignored in this implementation).
        y : torch.Tensor, shape (batch_size, state_dim)
            Current state(s) of the system.

        Returns
        -------
        torch.Tensor, shape (batch_size, state_dim)
            Estimated derivatives of each state.
        """
        # We ignore t because the vector field is autonomous. For
        # non-autonomous systems, one could concatenate t to y:
        # return self.net(torch.cat([y, t.expand_as(y[..., :1])], dim=-1))
        return self.net(y)
