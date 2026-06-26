from __future__ import annotations
from typing import Iterable, List, Optional, Union, Callable

import torch
import torch.nn as nn

def _activation_from_string(name: str) -> Callable[[], nn.Module]:
    """Return a PyTorch activation given its name."""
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
    return nn.Tanh


class MLP(nn.Module):
    """Multi-layer perceptron genérico baseado na sua NeuralODEFunc original.
    
    Será usado tanto para o Encoder quanto para o Decoder.
    """
    def __init__(self,
                 input_dim: int,
                 hidden_dims: Iterable[int],
                 activation: str,
                 output_dim: int) -> None:
        super().__init__()

        layers: List[nn.Module] = []
        prev_dim = input_dim
        activation_cls = _activation_from_string(activation)

        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(activation_cls())
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

        # Weight initialisation
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class KoopmanDynamics(nn.Module):
    """Campo vetorial linear para o espaço latente.
    
    Esta é a classe que será passada para o `odeint`. Ela modela a 
    equação dz/dt = K * z.
    """
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        # A matriz K de Koopman. Bias=False pois eh uma dinaminca linear pura
        self.K = nn.Linear(latent_dim, latent_dim, bias=False)
        
        nn.init.zeros_(self.K.weight)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Calcula a derivada no tempo no espaço latente.
        
        t: ignorado, pois o sistema é autônomo.
        z: estado latente atual.
        """
        return self.K(z)


class KoopmanNODE(nn.Module):
    """Classe principal que orquestra o Autoencoder de Koopman.
    
    Agrupa o Encoder, a dinâmica linear e o Decoder.
    """
    def __init__(self,
                 input_dim: int = 2,
                 latent_dim: int = 10, # Dimensão do espaço de Koopman
                 hidden_dims: Iterable[int] = (64, 64),
                 activation: str = 'tanh') -> None:
        super().__init__()
        
        # O Encoder mapeia do espaço original para o espaço latente
        self.encoder = MLP(input_dim, hidden_dims, activation, latent_dim)
        
        # O Decoder mapeia do espaço latente de volta para o original
        self.decoder = MLP(latent_dim, hidden_dims, activation, input_dim)
        
        # A matriz de dinâmica (para ser usada com o odeint)
        self.dynamics = KoopmanDynamics(latent_dim)