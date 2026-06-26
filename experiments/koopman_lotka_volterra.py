"""Run a Neural ODE experiment on the Lotka-Volterra system using Koopman Operator.

This script generates synthetic trajectories from the classical
predator-prey model, trains a neural network to approximate the
underlying linear vector field in a latent space using the Koopman
framework, and evaluates the trained model on held-out data.
"""

from __future__ import annotations
import argparse
from datetime import datetime

import numpy as np
import torch

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.dynamic_systems import lotka_volterra
from src.data_generation import generate_trajectories, split_trajectories, save_dataset
from src.koopman_models import KoopmanNODE
from src.koopman_trainer import train_koopman_node, select_solver
from src.koopman_evaluation import evaluate_model, plot_time_series, plot_phase_portrait, plot_vector_field, plot_latent_dynamics
from src.utils import set_seed, get_device

torch.set_float32_matmul_precision('high')


def main(args: argparse.Namespace) -> None:
    # Set random seeds
    set_seed(args.seed)
    device = get_device(args.gpu)

    print(f"Using device: {device}")
    
    # Creating the experiment dir name
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    experiment_name = f"{timestamp}_lotka_volterra_koopman"

    experiment_dir = os.path.join(args.results_dir, experiment_name)
    experiment_data_dir = os.path.join(experiment_dir, "data")

    os.makedirs(experiment_dir, exist_ok=False)
    os.makedirs(experiment_data_dir, exist_ok=True)

    print(f"Experiment directory: {experiment_dir}")

    # Generate synthetic data
    print("Generating trajectories...")
    # Sample random initial conditions within specified ranges
    rng = np.random.default_rng(args.seed)
    x0 = rng.uniform(args.x0_min, args.x0_max, size=args.num_trajectories)
    y0 = rng.uniform(args.y0_min, args.y0_max, size=args.num_trajectories)
    initial_conditions = np.stack([x0, y0], axis=1)
    t_eval, trajectories = generate_trajectories(
        lotka_volterra,
        t_span=(0.0, args.t_end),
        n_points=args.n_points,
        initial_conditions=initial_conditions,
        params={'alpha': args.alpha, 'beta': args.beta, 'delta': args.delta, 'gamma': args.gamma},
    )
    # Split into train/val/test
    datasets = split_trajectories(trajectories, train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed)
    # Save dataset for reproducibility
    dataset_path = os.path.join(experiment_data_dir, "lotka_volterra.npz")
    save_dataset(dataset_path, t_eval, datasets)

    model = KoopmanNODE(
        input_dim=2,
        latent_dim=args.latent_dim,
        hidden_dims=args.hidden_dims,
        activation=args.activation,
    )

    print("Training model...")
    history = train_koopman_node(
        model,
        train_data=datasets['train'],
        val_data=datasets['val'],
        t=t_eval,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        solver=args.solver,
        adjoint=args.adjoint,
        device=device,
        val_freq=args.val_freq,
        patience=args.patience,
    )
    
    # Evaluate on test data
    print("Evaluating model...")
    metrics = evaluate_model(
        model,
        data=datasets['test'],
        t=t_eval,
        solver=args.solver,
        adjoint=args.adjoint,
        device=device,
        batch_size=args.eval_batch_size,
    )
    print("Test MSE (mean ± std): {:.4e} ± {:.4e}".format(metrics['mse_mean'], metrics['mse_std']))
    print("Test relative error (mean ± std): {:.4e} ± {:.4e}".format(metrics['rel_error_mean'], metrics['rel_error_std']))

    # Save model parameters
    torch.save(model.state_dict(), os.path.join(experiment_dir, 'lotka_volterra_model.pt'))
    # Save training history as numpy arrays
    np.savez(os.path.join(experiment_dir, 'lotka_volterra_history.npz'), **history)

    with open(os.path.join(experiment_dir, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write("Lotka-Volterra Koopman Neural ODE Experiment\n")
        f.write(f"Timestamp: {timestamp}\n\n")
        f.write(f"Test MSE mean: {metrics['mse_mean']:.6e}\n")
        f.write(f"Test MSE std: {metrics['mse_std']:.6e}\n")
        f.write(f"Test relative error mean: {metrics['rel_error_mean']:.6e}\n")
        f.write(f"Test relative error std: {metrics['rel_error_std']:.6e}\n")

    # Plot sample trajectory and phase portrait for first test trajectory
    if args.plot:
        t = t_eval
        # Choose first trajectory in test set
        true_traj = datasets['test'][:, 0, :]
        
        # Compute prediction
        model.eval()
        with torch.no_grad():
            # Evaluate whole trajectory for the first test IC
            y0 = torch.tensor(true_traj[0], dtype=torch.float32, device=device).unsqueeze(0)
            solver_fn = select_solver(args.adjoint)
            
            # Fluxo Koopman
            z0 = model.encoder(y0)
            z_pred = solver_fn(model.dynamics, z0, torch.tensor(t, dtype=torch.float32, device=device), method=args.solver)
            pred = model.decoder(z_pred)
            
        pred_np = pred.cpu().numpy()[:, 0, :]
        z_pred_np = z_pred.cpu().numpy()[:, 0, :]

        # Time series
        plot_time_series(true_traj, pred_np, t, labels=('prey', 'predator'))
        # Phase portrait
        plot_phase_portrait(true_traj, pred_np)
        # Vector field
        plot_vector_field(model)
        # Latent dynamics
        plot_latent_dynamics(z_pred_np, t)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a Koopman Neural ODE on the Lotka-Volterra system.')
    # Data generation parameters
    parser.add_argument('--num_trajectories', type=int, default=20, help='Number of trajectories to generate')
    parser.add_argument('--t_end', type=float, default=40.0, help='End time of simulation')
    parser.add_argument('--n_points', type=int, default=10000, help='Number of time points per trajectory')
    parser.add_argument('--x0_min', type=float, default=0.5, help='Minimum initial x')
    parser.add_argument('--x0_max', type=float, default=1.5, help='Maximum initial x')
    parser.add_argument('--y0_min', type=float, default=0.5, help='Minimum initial y')
    parser.add_argument('--y0_max', type=float, default=1.5, help='Maximum initial y')
    parser.add_argument('--alpha', type=float, default=2.0/3.0, help='Lotka-Volterra parameter alpha')
    parser.add_argument('--beta', type=float, default=4.0/3.0, help='Lotka-Volterra parameter beta')
    parser.add_argument('--delta', type=float, default=1.0, help='Lotka-Volterra parameter delta')
    parser.add_argument('--gamma', type=float, default=1.0, help='Lotka-Volterra parameter gamma')
    # Split ratios
    parser.add_argument('--train_ratio', type=float, default=0.7, help='Fraction of trajectories for training')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='Fraction of trajectories for validation')
    # Model hyperparameters
    parser.add_argument('--latent_dim', type=int, default=10, help='Dimension of the Koopman latent space')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[64, 64], help='Sizes of hidden layers in the MLP')
    parser.add_argument('--activation', type=str, default='tanh', help='Activation function (tanh, relu, sigmoid, elu, leaky_relu)')
    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=2000, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size (number of trajectories)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--solver', type=str, default='dopri5', help='ODE solver method for training (dopri5, rk4, adams)')
    parser.add_argument('--adjoint', action='store_true', help='Use adjoint method for backpropagation')
    parser.add_argument('--val_freq', type=int, default=20, help='How often (in epochs) to compute validation loss')
    parser.add_argument('--patience', type=int, default=None, help='Early stopping patience based on validation loss')
    # Evaluation hyperparameters
    parser.add_argument('--eval_batch_size', type=int, default=None, help='Batch size for evaluation (None for all)')
    # Other parameters
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--gpu', action='store_true', help='Use GPU if available')
    parser.add_argument('--plot', action='store_true', help='Plot sample results after training')
    parser.add_argument('--results_dir', type=str, default='../results', help='Directory to store results')
    args = parser.parse_args()
    main(args)