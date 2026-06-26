"""Run a Neural ODE experiment on the Van der Pol oscillator.

This script generates synthetic trajectories from the Van der Pol
oscillator, trains a neural network to approximate the underlying vector
field using the Neural ODE framework, and evaluates the trained model on
held-out data. Visualisations of sample trajectories and the learned
vector field are saved to the results directory. Hyperparameters can
be configured via command-line arguments.
"""

from __future__ import annotations
import argparse
from datetime import datetime

import numpy as np
import torch

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.dynamic_systems import van_der_pol
from src.data_generation import generate_trajectories, split_trajectories, save_dataset
from src.koopman_models import KoopmanNODE
from src.koopman_trainer import train_koopman_node, select_solver
from src.koopman_evaluation import evaluate_model, plot_time_series, plot_phase_portrait, plot_vector_field, plot_latent_dynamics
from src.utils import set_seed, get_device


def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_device(args.gpu)

    print(f"Using device: {device}")

    # Creating the experiment dir name
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    experiment_name = f"{timestamp}_van_der_pol_koopman"

    experiment_dir = os.path.join(args.results_dir, experiment_name)
    experiment_data_dir = os.path.join(experiment_dir, "data")

    os.makedirs(experiment_dir, exist_ok=False)
    os.makedirs(experiment_data_dir, exist_ok=True)

    print(f"Experiment directory: {experiment_dir}")

    # Generate synthetic data
    print("Generating trajectories...")
    rng = np.random.default_rng(args.seed)
    x0 = rng.uniform(args.x0_min, args.x0_max, size=args.num_trajectories)
    y0 = rng.uniform(args.y0_min, args.y0_max, size=args.num_trajectories)
    initial_conditions = np.stack([x0, y0], axis=1)
    t_eval, trajectories = generate_trajectories(
        van_der_pol,
        t_span=(0.0, args.t_end),
        n_points=args.n_points,
        initial_conditions=initial_conditions,
        params={'mu': args.mu},
    )
    datasets = split_trajectories(trajectories, train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed)
    dataset_path = os.path.join(experiment_data_dir, "van_der_pol.npz")
    save_dataset(dataset_path, t_eval, datasets)

    # Build model
    model = KoopmanNODE(
        input_dim=2,
        latent_dim=10,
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

    # Save results
    torch.save(model.state_dict(), os.path.join(experiment_dir, 'van_der_pol_model.pt'))
    np.savez(os.path.join(experiment_dir, 'van_der_pol_history.npz'), **history)

    with open(os.path.join(experiment_dir, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write("Van-Der-Pol Neural ODE Experiment\n")
        f.write(f"Timestamp: {timestamp}\n\n")
        f.write(f"Test MSE mean: {metrics['mse_mean']:.6e}\n")
        f.write(f"Test MSE std: {metrics['mse_std']:.6e}\n")
        f.write(f"Test relative error mean: {metrics['rel_error_mean']:.6e}\n")
        f.write(f"Test relative error std: {metrics['rel_error_std']:.6e}\n")

    # Visualise sample trajectory
    if args.plot:
        # Use first test trajectory
        t = t_eval
        true_traj = datasets['test'][:, 0, :]
        model.eval()
        with torch.no_grad():
            y0 = torch.tensor(true_traj[0], dtype=torch.float32, device=device).unsqueeze(0)
            solver_fn = select_solver(args.adjoint)

            z0 = model.encoder(y0)
            z_pred = solver_fn(model.dynamics, z0, torch.tensor(t, dtype=torch.float32, device=device), method=args.solver)
            pred = model.decoder(z_pred)

        pred_np = pred.cpu().numpy()[:, 0, :]
        z_pred_np = z_pred.cpu().numpy()[:, 0, :]

        plot_time_series(true_traj, pred_np, t, labels=('x', 'y'))
        plot_phase_portrait(true_traj, pred_np)
        plot_vector_field(model)
        plot_latent_dynamics(z_pred_np, t)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a Neural ODE on the Van der Pol oscillator.')
    parser.add_argument('--num_trajectories', type=int, default=20)
    parser.add_argument('--t_end', type=float, default=40.0)
    parser.add_argument('--n_points', type=int, default=10000)
    parser.add_argument('--x0_min', type=float, default=-2.0)
    parser.add_argument('--x0_max', type=float, default=2.0)
    parser.add_argument('--y0_min', type=float, default=-2.0)
    parser.add_argument('--y0_max', type=float, default=2.0)
    parser.add_argument('--mu', type=float, default=2.0, help='Nonlinearity parameter for Van der Pol')
    parser.add_argument('--train_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[64, 64])
    parser.add_argument('--activation', type=str, default='tanh')
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--solver', type=str, default='dopri5')
    parser.add_argument('--adjoint', action='store_true')
    parser.add_argument('--val_freq', type=int, default=20)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--eval_batch_size', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--results_dir', type=str, default='../results')
    args = parser.parse_args()
    main(args)