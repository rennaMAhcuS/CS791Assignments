### Add necessary imports ###
from acquisition_functions import expected_improvement, probability_of_improvement
from kernels import rbf_kernel, matern_kernel, rational_quadratic_kernel
from train_test import train_and_test_NN, train_and_test_CNN
from utils import gaussian_process_predict, optimize_hyperparameters, seed_everything
import argparse
from torchvision import datasets, transforms
import torch
import math
import random


def parse_args():
    parser = argparse.ArgumentParser(description='Train and Test Models with Hyperparameters')
    # Add arguments as per requirements
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--model_type', type=str, choices=['nn', 'cnn'], default='nn', help='Type of model to use')
    parser.add_argument('--acquisition_function', type=str, choices=['ei', 'pi'], default='ei', help='Acquisition function to use')
    parser.add_argument('--kernel', type=str, choices=['rbf', 'matern', 'rational_quadratic'], default='rbf', help='Kernel function to use')
    parser.add_argument('--max_budget', type=int, default=25, help='Maximum budget for hyperparameter optimization')
    parser.add_argument('--init_points', type=int, default=10, help='Number of initial random points for hyperparameter optimization')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device number to use')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    seed_everything(args.seed)

    assert args.max_budget >= args.init_points, "max_budget should be greater than init_points"

    if args.kernel == 'rbf':
        kernel_func = rbf_kernel
    elif args.kernel == 'matern':
        kernel_func = matern_kernel
    elif args.kernel == 'rational_quadratic':
        kernel_func = rational_quadratic_kernel

    if args.acquisition_function == 'ei':
        acquisition_func = expected_improvement
    elif args.acquisition_function == 'pi':
        acquisition_func = probability_of_improvement

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_validation_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_size = int(0.8 * len(train_validation_dataset))
    validation_size = len(train_validation_dataset) - train_size
    train_dataset, validation_dataset = torch.utils.data.random_split(train_validation_dataset, [train_size, validation_size])
    train_val_datasets = (train_dataset, validation_dataset)  # Give this as input to train_and_test_NN or train_and_test_CNN functions

    # ==========================
    # === Task 0 / MLP Test ===
    # ==========================
    if args.model_type == 'nn':
        print("\n=== Training SimpleNN ===")
        hyperparams = {
            'batch_size': 128,
            'learning_rate': 0.001,
            'weight_decay': 1e-4,
            'num_epochs': 5,
            'hidden_size': 500,
            'dropout_rate': 0.5
        }
        accuracy = train_and_test_NN(train_val_datasets, hyperparams,
                                     device=device)
        print(f"\nValidation Accuracy (SimpleNN): {accuracy:.2f}%")
        exit(0)

    # ==========================
    # === Task 2: CNN + BO ===
    # ==========================
    if args.model_type == 'cnn':

        # ---- Hyperparameter Search Space ----
        space = {
            'base_channels': [32, 48, 64],
            'kernel_size': [3, 5],
            'dropout_rate': (0.0, 0.5),
            'learning_rate': ('log', 1e-5, 1e-2),
            'weight_decay': ('log', 1e-6, 1e-3),
            'batch_size': [64, 128, 256],
            'num_epochs': [5],
            'optimizer': ['adam', 'sgd'],
        }

        # ---- Convert HP dict → vector ----
        def hp_to_vec(hp):
            return torch.tensor([
                float(hp['base_channels']),
                float(hp['kernel_size']),
                float(hp['dropout_rate']),
                math.log10(float(hp['learning_rate'])),
                math.log10(float(hp['weight_decay'])),
                float(hp['batch_size']),
                0.0 if str(hp['optimizer']).lower() == 'adam' else 1.0,
            ], dtype=torch.float32)

        # ---- Sample random point from space ----
        def sample_space():
            hp = {}
            for k, v in space.items():
                if isinstance(v, list):
                    hp[k] = random.choice(v)
                elif isinstance(v, tuple) and v[0] == 'log':
                    lo, hi = math.log10(v[1]), math.log10(v[2])
                    hp[k] = 10 ** random.uniform(lo, hi)
                elif isinstance(v, tuple) and isinstance(v[0], float):
                    lo, hi = v
                    hp[k] = random.uniform(lo, hi)
                else:
                    raise ValueError(f"Unsupported space for {k}")
            hp['batch_size'] = int(hp['batch_size'])
            hp['kernel_size'] = int(hp['kernel_size'])
            hp['base_channels'] = int(hp['base_channels'])
            return hp

        # ---- Discretize space for BO candidate evaluation ----
        def discretize_space(num_points_per_dim=4):
            grid = []
            for k, v in space.items():
                if isinstance(v, list):
                    grid.append([(k, val) for val in v])
                elif isinstance(v, tuple) and v[0] == 'log':
                    lo, hi = math.log10(v[1]), math.log10(v[2])
                    vals = [10 ** (lo + i * (hi - lo) / (num_points_per_dim - 1)) for i in range(num_points_per_dim)]
                    grid.append([(k, val) for val in vals])
                elif isinstance(v, tuple) and isinstance(v[0], float):
                    lo, hi = v
                    vals = [lo + i * (hi - lo) / (num_points_per_dim - 1) for i in range(num_points_per_dim)]
                    grid.append([(k, val) for val in vals])
            candidates = [{}]
            for dim in grid:
                new_cand = []
                for base in candidates:
                    for k, val in dim:
                        b2 = dict(base)
                        b2[k] = val
                        new_cand.append(b2)
                candidates = new_cand
            for c in candidates:
                c['batch_size'] = int(round(c['batch_size']))
                c['kernel_size'] = int(round(c['kernel_size']))
                c['base_channels'] = int(round(c['base_channels']))
            return candidates

        print("\n=== Task 2: CNN + Bayesian Optimization ===")

        # ---- Warmup Phase ----
        X_list, y_list, hp_list = [], [], []

        for i in range(args.init_points):
            hp = sample_space()
            print(f"[Warmup {i + 1}] Hyperparameters: {hp}")
            acc = train_and_test_CNN(train_val_datasets, hp, seed=args.seed,
                                     device=device)
            X_list.append(hp_to_vec(hp))
            y_list.append([acc])
            hp_list.append(hp)

        X = torch.stack(X_list)
        y = torch.tensor(y_list, dtype=torch.float32)

        # ---- Candidates for BO ----
        candidates = discretize_space(num_points_per_dim=4)
        candidate_mat = torch.stack([hp_to_vec(c) for c in candidates])

        # ---- Initial GP Hyperparameters ----
        ls_opt, sf_opt = optimize_hyperparameters(X, y, kernel_func, noise=1e-3,
                                                  device=device)

        # ---- BO Iterations ----
        for step in range(args.max_budget - args.init_points):
            mu, sigma = gaussian_process_predict(
                X, y, candidate_mat, kernel_func,
                length_scale=ls_opt, sigma_f=sf_opt, noise=1e-3, device=device
            )

            sigma = torch.clamp(sigma, min=1e-6)  # numerical safety
            f_best = y.max().item()
            acq_vals = acquisition_func(mu, sigma, f_best, xi=0.01).reshape(-1)

            # --- IMPORTANT: avoid re-sampling already-evaluated candidates ---
            # compute squared distances between each candidate and each evaluated X
            # candidate_mat: (num_candidates, dim), X: (num_evaluated, dim)
            with torch.no_grad():
                # ensure same device/dtype
                cand = candidate_mat.to(X.device).to(X.dtype)
                # pairwise squared distances: (num_candidates, num_evaluated)
                diff = cand.unsqueeze(1) - X.unsqueeze(0)            # (C, E, D)
                sqdist = (diff ** 2).sum(dim=2)                     # (C, E)
                min_sqdist, _ = sqdist.min(dim=1)                   # (C,)
                already_seen_mask = (min_sqdist <= 1e-8)            # True -> this candidate was already evaluated

            # set acquisition for seen candidates to -inf so they are never selected again
            acq_vals = acq_vals.clone()
            acq_vals[already_seen_mask] = float("-inf")

            # tiny jitter to break ties deterministically but differently across runs
            jitter = (torch.rand_like(acq_vals) * 1e-9)
            acq_vals = acq_vals + jitter

            print(f"\n[BO Iter {step + 1}] f_best={f_best:.2f}")
            print("mu:", mu[:3].flatten().tolist())
            print("sigma:", sigma[:3].flatten().tolist())
            print("acq:", acq_vals[:3].tolist())

            # if all candidates are seen (unlikely), break
            if torch.isneginf(acq_vals).all():
                print("[BO] All discrete candidates have been evaluated. Stopping early.")
                break

            best_idx = torch.argmax(acq_vals).item()
            next_hp = candidates[best_idx]
            print(f"[BO] Next sampled HP: {next_hp}")

            # Consider not reseeding the training every time to allow some stochasticity in training
            acc = train_and_test_CNN(train_val_datasets, next_hp, seed=None,
                                     device=device)

            X = torch.cat([X, hp_to_vec(next_hp).unsqueeze(0)], dim=0)
            y = torch.cat([y, torch.tensor([[acc]], dtype=torch.float32, device=y.device)], dim=0)
            hp_list.append(next_hp)

            if (step + 1) % 5 == 0:
                ls_opt, sf_opt = optimize_hyperparameters(X, y, kernel_func,
                                                          noise=1e-3,
                                                          device=device)

        # ---- Report Best ----
        best_idx = torch.argmax(y.reshape(-1)).item()
        best_hp = hp_list[best_idx]
        best_val = y[best_idx].item()

        print("\n=== BO Finished (CNN) ===")
        print("Best hyperparameters:", best_hp)
        print(f"Best validation accuracy: {best_val:.2f}%")
