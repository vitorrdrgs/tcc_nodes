"""Generalisation experiment for trained Neural ODE models.

This script loads a trained Neural ODE model and evaluates it on
trajectories generated from initial conditions outside the training
range. The purpose is to assess the model's ability to extrapolate to
unseen states. The script supports both the Lotka–Volterra and
Van der Pol systems depending on the command‑line argument ``--system``.
"""

from __future__ import annotations
import argparse
from datetime import datetime
import json

import numpy as np
import torch

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.dynamic_systems import lotka_volterra, van_der_pol
from src.data_generation import generate_trajectories, save_dataset
from src.models import NeuralODEFunc
from src.trainer import select_solver
from src.evaluation import evaluate_model, plot_time_series, plot_phase_portrait, plot_vector_field
from src.utils import set_seed, get_device


def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_device(args.gpu)

    # Creating the experiment dir name
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    experiment_name = f"{timestamp}_generalisation_{args.system}"

    experiment_dir = os.path.join(args.results_dir, experiment_name)
    experiment_data_dir = os.path.join(experiment_dir, "data")

    os.makedirs(experiment_dir, exist_ok=False)
    os.makedirs(experiment_data_dir, exist_ok=True)

    print(f"Generalisation experiment directory: {experiment_dir}")

    # Choose system
    if args.system == 'lotka_volterra':
        system_func = lotka_volterra
        params = {'alpha': args.alpha, 'beta': args.beta, 'delta': args.delta, 'gamma': args.gamma}
        ic_ranges = ((args.x0_min, args.x0_max), (args.y0_min, args.y0_max))
        default_arch = args.hidden_dims
    elif args.system == 'van_der_pol':
        system_func = van_der_pol
        params = {'mu': args.mu}
        ic_ranges = ((args.x0_min, args.x0_max), (args.y0_min, args.y0_max))
        default_arch = args.hidden_dims
    else:
        raise ValueError('Unknown system: ' + args.system)

    # Generate generalisation initial conditions outside training range
    rng = np.random.default_rng(args.seed)
    x0 = rng.uniform(ic_ranges[0][0], ic_ranges[0][1], size=args.num_trajectories)
    y0 = rng.uniform(ic_ranges[1][0], ic_ranges[1][1], size=args.num_trajectories)
    initial_conditions = np.stack([x0, y0], axis=1)
    t_eval, trajectories = generate_trajectories(
        system_func,
        t_span=(0.0, args.t_end),
        n_points=args.n_points,
        initial_conditions=initial_conditions,
        params=params,
    )
    # Save generated dataset
    if args.save_data:
        dataset_path = os.path.join(experiment_data_dir, f"generalisation_{args.system}.npz")
        save_dataset(dataset_path, t_eval, {"test": trajectories})

    # Load trained model
    # Determine state dimension from system (always 2 in this project)
    input_dim = trajectories.shape[2]
    # Hidden dims provided in args.hidden_dims; else defaults to those used during training
    model = NeuralODEFunc(input_dim=input_dim, hidden_dims=default_arch, activation=args.activation)
    # Load state dict
    model_path = args.model_path
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f'Model file not found: {model_path}')
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)

    # Evaluate
    metrics = evaluate_model(
        model,
        data=trajectories,
        t=t_eval,
        solver=args.solver,
        adjoint=args.adjoint,
        device=device,
        batch_size=args.eval_batch_size,
    )
    print("Generalisation MSE (mean ± std): {:.4e} ± {:.4e}".format(metrics['mse_mean'], metrics['mse_std']))
    print("Generalisation relative error (mean ± std): {:.4e} ± {:.4e}".format(metrics['rel_error_mean'], metrics['rel_error_std']))

    # Save metrics
    metrics_path = os.path.join(experiment_dir, f"generalisation_{args.system}_metrics.json")

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    config_path = os.path.join(experiment_dir, "config.json")

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    # Plot sample trajectory
    if args.plot:
        t = t_eval
        true_traj = trajectories[:, 0, :]
        model.eval()
        with torch.no_grad():
            y0 = torch.tensor(true_traj[0], dtype=torch.float32, device=device).unsqueeze(0)
            solver_fn = select_solver(args.adjoint)
            pred = solver_fn(model, y0, torch.tensor(t, dtype=torch.float32, device=device), method=args.solver)
        pred_np = pred.cpu().numpy()[:, 0, :]
        if input_dim == 2:
            plot_time_series(true_traj, pred_np, t, labels=('x', 'y'))
            plot_phase_portrait(true_traj, pred_np)
        plot_vector_field(model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generalisation test for a trained Neural ODE.')
    parser.add_argument('--system', type=str, choices=['lotka_volterra', 'van_der_pol'], required=True)
    parser.add_argument('--num_trajectories', type=int, default=10)
    parser.add_argument('--t_end', type=float, default=20.0)
    parser.add_argument('--n_points', type=int, default=1000)
    parser.add_argument('--x0_min', type=float, default=2.0, help='Minimum initial x for generalisation set')
    parser.add_argument('--x0_max', type=float, default=3.0, help='Maximum initial x for generalisation set')
    parser.add_argument('--y0_min', type=float, default=2.0, help='Minimum initial y for generalisation set')
    parser.add_argument('--y0_max', type=float, default=3.0, help='Maximum initial y for generalisation set')
    # System parameters (for generating trajectories)
    parser.add_argument('--alpha', type=float, default=2.0/3.0)
    parser.add_argument('--beta', type=float, default=4.0/3.0)
    parser.add_argument('--delta', type=float, default=1.0)
    parser.add_argument('--gamma', type=float, default=1.0)
    parser.add_argument('--mu', type=float, default=2.0)
    # Model loading
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[64, 64])
    parser.add_argument('--activation', type=str, default='tanh')
    # Evaluation
    parser.add_argument('--solver', type=str, default='dopri5')
    parser.add_argument('--adjoint', action='store_true')
    parser.add_argument('--eval_batch_size', type=int, default=None)
    # Misc
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--save_data', action='store_true')
    parser.add_argument('--results_dir', type=str, default='../results/generalisation')
    args = parser.parse_args()
    main(args)