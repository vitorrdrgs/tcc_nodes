"""Run a Neural ODE experiment using Direct Vector Field Regression from a CSV.

This script reads pre-sampled points and their corresponding vector field
derivatives from a CSV file. It trains a Neural Network to approximate
the field directly (supervised regression) and then uses the trained
model inside a Neural ODE framework to simulate trajectories.
"""

import argparse
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split
import matplotlib.pyplot as plt

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models import NeuralODEFunc
from src.vector_field_trainer import train_vector_field
from src.evaluation import plot_phase_portrait, plot_vector_field
from src.utils import set_seed, get_device

try:
    from torchdiffeq import odeint
except ImportError:
    raise ImportError("torchdiffeq is required for evaluation. Install via `pip install torchdiffeq`.")

def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_device(args.gpu)
    print(f"Using device: {device}")

    # Setup directories
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    experiment_dir = os.path.join(args.results_dir, f"{timestamp}_csv_regression")
    os.makedirs(experiment_dir, exist_ok=True)

    print(f"Loading data from {args.csv_path}...")
    df = pd.read_csv(args.csv_path)
    
    # Assumes columns: x, y, dx, dy
    states_np = df[['x', 'y']].values.astype(np.float32)
    derivatives_np = df[['dx', 'dy']].values.astype(np.float32)

    states_tensor = torch.tensor(states_np)
    derivatives_tensor = torch.tensor(derivatives_np)

    # Create PyTorch Datasets and Split
    dataset = TensorDataset(states_tensor, derivatives_tensor)
    
    total_size = len(dataset)
    train_size = int(args.train_ratio * total_size)
    val_size = total_size - train_size
    
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Total points: {total_size} | Train: {train_size} | Val: {val_size}")

    # Build Model (Original NeuralODEFunc - Dim 2 -> Dim 2, sem o Koopman ainda)
    model = NeuralODEFunc(
        input_dim=2,
        hidden_dims=args.hidden_dims,
        activation=args.activation,
    )

    # Train Model via Vector Field Regression
    print("\nTraining model via direct regression...")
    history = train_vector_field(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        lr=args.lr,
        device=device,
        val_freq=args.val_freq,
        patience=args.patience
    )

    # Save model weights
    torch.save(model.state_dict(), os.path.join(experiment_dir, 'vector_field_model.pt'))
    
    # Evaluate and Plot (Integrating via odeint to test the learned field)
    if args.plot:
        print("\nSimulating trajectories to evaluate the learned vector field...")
        model.eval()
        
        # Define simulation time
        t_eval = torch.linspace(0, args.t_end, args.n_points).to(device)
        
        with torch.no_grad():
            # Pick a few random initial conditions from the validation set to test
            sample_states, _ = next(iter(val_loader))
            y0 = sample_states[:3].to(device) # Test 3 trajectories
            
            # Integrate the learned field
            pred_trajectories = odeint(model, y0, t_eval, method=args.solver)
        
        pred_np = pred_trajectories.cpu().numpy()
        
        # Plot Phase Portrait
        # We pass dummy true_traj just to satisfy the plot signature if needed, 
        # or plot each trajectory independently
        plt.style.use('seaborn-v0_8-darkgrid')
        plt.figure(figsize=(7, 6))
        for i in range(y0.size(0)):
            plt.plot(pred_np[:, i, 0], pred_np[:, i, 1], label=f'Traj {i+1}')
            plt.scatter(pred_np[0, i, 0], pred_np[0, i, 1], color='black', zorder=5)
        plt.title("Simulated Trajectories from Learned Vector Field")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend()
        plt.show()

        # Plot Vector Field
        plot_vector_field(model, device=device)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Neural ODE via CSV Vector Field Regression.')
    parser.add_argument('--csv_path', type=str, required=True, help='Path to the CSV file (columns: x,y,dx,dy)')
    parser.add_argument('--train_ratio', type=float, default=0.8, help='Fraction of points for training')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[128, 128, 128], help='Hidden layers')
    parser.add_argument('--activation', type=str, default='tanh', help='Activation function')
    parser.add_argument('--epochs', type=int, default=500, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for points')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--val_freq', type=int, default=10, help='Validation frequency')
    parser.add_argument('--patience', type=int, default=50, help='Early stopping patience')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--gpu', action='store_true', help='Use GPU if available')
    parser.add_argument('--plot', action='store_true', help='Plot simulations after training')
    parser.add_argument('--results_dir', type=str, default='../results', help='Directory to store results')
    
    # Simulation params for the plotting phase
    parser.add_argument('--t_end', type=float, default=20.0, help='End time for simulation test')
    parser.add_argument('--n_points', type=int, default=1000, help='Time steps for simulation test')
    parser.add_argument('--solver', type=str, default='dopri5', help='ODE solver for test integration')

    args = parser.parse_args()
    main(args)