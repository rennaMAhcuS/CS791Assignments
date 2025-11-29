import matplotlib.pyplot as plt
from acquisition_functions import expected_improvement, probability_of_improvement
from kernels import rbf_kernel, matern_kernel, rational_quadratic_kernel
from train_test import train_and_test_NN, train_and_test_CNN
from utils import gaussian_process_predict, optimize_hyperparameters, seed_everything
import argparse
from torchvision import datasets, transforms
import torch
import math
import random
import os
import csv
import matplotlib

matplotlib.use("Agg")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and Test Models with Hyperparameters"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--task",
        type=str,
        choices=["task0", "task1", "task2"],
        default="task2",
        help="Which task to run: task0=MLP test, task1=single BO+plot, task2=full BO",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["nn", "cnn"],
        default="nn",
        help="Type of model to use",
    )
    parser.add_argument(
        "--acquisition_function",
        type=str,
        choices=["ei", "pi"],
        default="ei",
        help="Acquisition function to use",
    )
    parser.add_argument(
        "--kernel",
        type=str,
        choices=["rbf", "matern", "rational_quadratic"],
        default="rbf",
        help="Kernel function to use",
    )
    parser.add_argument(
        "--max_budget",
        type=int,
        default=50,
        help="Maximum budget for hyperparameter optimization",
    )
    parser.add_argument(
        "--init_points",
        type=int,
        default=10,
        help="Number of initial random points for hyperparameter optimization",
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU device number to use")
    parser.add_argument(
        "--plots_dir",
        type=str,
        default="report_plots",
        help="Directory to save BO progression plots and CSVs",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    seed_everything(args.seed)

    assert (
        args.max_budget >= args.init_points
    ), "max_budget should be greater than init_points"

    if args.kernel == "rbf":
        kernel_func = rbf_kernel
    elif args.kernel == "matern":
        kernel_func = matern_kernel
    elif args.kernel == "rational_quadratic":
        kernel_func = rational_quadratic_kernel

    if args.acquisition_function == "ei":
        acquisition_func = expected_improvement
    elif args.acquisition_function == "pi":
        acquisition_func = probability_of_improvement

    if args.gpu is None or args.gpu < 0 or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.gpu}")

    os.makedirs(args.plots_dir, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
        ]
    )

    train_validation_dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )
    train_size = int(0.8 * len(train_validation_dataset))
    validation_size = len(train_validation_dataset) - train_size
    train_dataset, validation_dataset = torch.utils.data.random_split(
        train_validation_dataset, [train_size, validation_size]
    )
    train_val_datasets = (
        train_dataset,
        validation_dataset,
    )

    space = {
        "base_channels": [32, 48, 64],
        "kernel_size": [3, 5],
        "dropout_rate": (0.0, 0.5),
        "learning_rate": ("log", 1e-5, 1e-2),
        "weight_decay": ("log", 1e-6, 1e-3),
        "batch_size": [64, 128, 256],
        "num_epochs": [5],
        "optimizer": ["adam", "sgd"],
    }

    def hp_to_vec(hp, device=device):
        return torch.tensor(
            [
                float(hp["base_channels"]),
                float(hp["kernel_size"]),
                float(hp["dropout_rate"]),
                math.log10(float(hp["learning_rate"])),
                math.log10(float(hp["weight_decay"])),
                float(hp["batch_size"]),
                0.0 if str(hp["optimizer"]).lower() == "adam" else 1.0,
            ],
            dtype=torch.float32,
            device=device,
        )

    def sample_space():
        hp = {}
        for k, v in space.items():
            if isinstance(v, list):
                hp[k] = random.choice(v)
            elif isinstance(v, tuple) and v[0] == "log":
                lo, hi = math.log10(v[1]), math.log10(v[2])
                hp[k] = 10 ** random.uniform(lo, hi)
            elif isinstance(v, tuple) and isinstance(v[0], float):
                lo, hi = v
                hp[k] = random.uniform(lo, hi)
            else:
                raise ValueError(f"Unsupported space for {k}")
        hp["batch_size"] = int(hp["batch_size"])
        hp["kernel_size"] = int(hp["kernel_size"])
        hp["base_channels"] = int(hp["base_channels"])
        return hp

    def discretize_space(num_points_per_dim=4):
        grid = []
        for k, v in space.items():
            if isinstance(v, list):
                grid.append([(k, val) for val in v])
            elif isinstance(v, tuple) and v[0] == "log":
                lo, hi = math.log10(v[1]), math.log10(v[2])
                vals = [
                    10 ** (lo + i * (hi - lo) / (num_points_per_dim - 1))
                    for i in range(num_points_per_dim)
                ]
                grid.append([(k, val) for val in vals])
            elif isinstance(v, tuple) and isinstance(v[0], float):
                lo, hi = v
                vals = [
                    lo + i * (hi - lo) / (num_points_per_dim - 1)
                    for i in range(num_points_per_dim)
                ]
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
            c["batch_size"] = int(round(c["batch_size"]))
            c["kernel_size"] = int(round(c["kernel_size"]))
            c["base_channels"] = int(round(c["base_channels"]))
        return candidates

    X_list, y_list, hp_list = [], [], []

    for i in range(args.init_points):
        hp = sample_space()
        print(f"[Warmup {i + 1}] Hyperparameters: {hp}")
        if args.task == "task2":
            acc = train_and_test_CNN(
                train_val_datasets, hp, seed=args.seed, device=device
            )
        else:
            acc = train_and_test_NN(
                train_val_datasets, hp, seed=args.seed, device=device
            )

        X_list.append(hp_to_vec(hp, device=device))
        y_list.append([acc])
        hp_list.append(hp)

    if args.task == "task0":
        exit(0)

    X = torch.stack(X_list).to(device)
    y = torch.tensor(y_list, dtype=torch.float32, device=device)

    y_history = [float(v[0]) for v in y_list]
    best_so_far = [max(y_history[: i + 1]) for i in range(len(y_history))]

    candidates = discretize_space(num_points_per_dim=4)
    candidate_mat = torch.stack([hp_to_vec(c, device=device) for c in candidates]).to(
        device
    )

    ls_opt, sf_opt = optimize_hyperparameters(
        X, y, kernel_func, noise=1e-3, device=device
    )

    for step in range(args.max_budget - args.init_points):
        mu, sigma = gaussian_process_predict(
            X,
            y,
            candidate_mat,
            kernel_func,
            length_scale=ls_opt,
            sigma_f=sf_opt,
            noise=1e-3,
            device=device,
        )

        sigma = torch.clamp(sigma, min=1e-6)  # numerical safety
        f_best = y.max().item()
        acq_vals = acquisition_func(mu, sigma, f_best, xi=0.01).reshape(-1)

        with torch.no_grad():
            cand = candidate_mat.to(X.device).to(X.dtype)
            diff = cand.unsqueeze(1) - X.unsqueeze(0)  # (C, E, D)
            sqdist = (diff**2).sum(dim=2)  # (C, E)
            min_sqdist, _ = sqdist.min(dim=1)  # (C,)
            already_seen_mask = min_sqdist <= 1e-8

        acq_vals = acq_vals.clone().to(device)
        acq_vals[already_seen_mask] = float("-inf")
        jitter = torch.rand_like(acq_vals) * 1e-9
        acq_vals = acq_vals + jitter

        print(f"\n[BO Iter {step + 1}] f_best={f_best:.2f}")
        print("mu:", mu[:3].flatten().tolist())
        print("sigma:", sigma[:3].flatten().tolist())
        print("acq:", acq_vals[:3].tolist())

        if torch.isneginf(acq_vals).all():
            print("[BO] All discrete candidates have been evaluated. Stopping early.")
            break

        best_idx = torch.argmax(acq_vals).item()
        next_hp = candidates[best_idx]
        print(f"[BO] Next sampled HP: {next_hp}")

        if args.task == "task2":
            acc = train_and_test_CNN(
                train_val_datasets, next_hp, seed=None, device=device
            )
        else:
            acc = train_and_test_NN(
                train_val_datasets, next_hp, seed=None, device=device
            )

        X = torch.cat([X, hp_to_vec(next_hp, device=device).unsqueeze(0)], dim=0)
        y = torch.cat(
            [y, torch.tensor([[acc]], dtype=torch.float32, device=device)], dim=0
        )
        hp_list.append(next_hp)

        y_history.append(float(acc))
        best_so_far.append(max(best_so_far[-1], float(acc)))

        if (step + 1) % 5 == 0:
            ls_opt, sf_opt = optimize_hyperparameters(
                X, y, kernel_func, noise=1e-3, device=device
            )

    best_idx = torch.argmax(y.reshape(-1)).item()
    best_hp = hp_list[best_idx]
    best_val = float(y[best_idx].item())

    print("\n=== BO Finished (CNN) ===")
    print("Best hyperparameters:", best_hp)
    print(f"Best validation accuracy: {best_val:.2f}%")

    kernel_name = args.kernel
    acq_name = args.acquisition_function
    basename = f"{kernel_name}_{acq_name}_progress"
    csv_path = os.path.join(args.plots_dir, f"{basename}_{args.task}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "type", "validation_accuracy", "best_so_far"])
        # warmup entries: type = 'warmup'
        for i, acc in enumerate(y_history[: args.init_points]):
            writer.writerow([i, "warmup", acc, best_so_far[i]])
        # BO iterations
        for i, acc in enumerate(y_history[args.init_points :], start=args.init_points):
            writer.writerow([i, "bo", acc, best_so_far[i]])

    png_path = os.path.join(args.plots_dir, f"{basename}_{args.task}.png")
    iters = list(range(len(y_history)))
    y_np = y_history
    best_np = best_so_far

    plt.figure(figsize=(8, 5))
    plt.plot(iters, y_np, marker="o", linestyle="--", label="validation_accuracy")
    if args.init_points > 0:
        plt.scatter(
            iters[: args.init_points],
            y_np[: args.init_points],
            c="C1",
            marker="o",
            label="warmup",
        )
        plt.scatter(
            iters[args.init_points :],
            y_np[args.init_points :],
            c="C2",
            marker="s",
            label="bo_iter",
        )
    plt.plot(iters, best_np, linestyle="-", linewidth=2, label="best_so_far")
    plt.xlabel("Iteration (warmup first, then BO)")
    plt.ylabel("Validation Accuracy (%)")
    plt.title(f"BO progression - kernel: {kernel_name}, acq: {acq_name}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path)
    plt.close()

    print(f"Saved progression CSV to: {csv_path}")
    print(f"Saved progression plot to: {png_path}")
