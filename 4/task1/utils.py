### Add necessary imports ###
import random

import numpy as np
import torch


def seed_everything(seed):
    """Set random seed for all libraries to ensure reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():  # GPU operation have separate seed
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    random.seed(seed)


def log_marginal_likelihood(x_train, y_train, kernel_func, length_scale, sigma_f, noise=1e-4):
    """
    Compute the log-marginal likelihood.
    x_train: Training inputs (num_train_samples, num_hyperparameters)
    y_train: Training targets (num_train_samples, 1)

    Returns:
    log_likelihood: Scalar log-marginal likelihood value
    """

    if isinstance(x_train, list):
        x_train = torch.tensor(x_train, dtype=torch.float32)
    if isinstance(y_train, list):
        y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    # Compute kernel matrix with noise
    n = x_train.shape[0]
    K = kernel_func(x_train, x_train, length_scale, sigma_f) + noise * torch.eye(n, device=x_train.device,
                                                                                 dtype=x_train.dtype)
    # Cholesky decomposition
    try:
        L = torch.linalg.cholesky(K)
    except Exception:
        L = torch.linalg.cholesky(K + 1e-5 * torch.eye(K.shape[0], device=K.device))
    # Solve for alpha: K^{-1} y = (L L^T)^{-1} y
    # First solve L v = y, then L^T alpha = v
    v = torch.linalg.solve_triangular(L, y_train, upper=False)
    alpha = torch.linalg.solve_triangular(L.T, v, upper=True)
    # Compute log marginal likelihood
    logdet = torch.log(torch.diag(L)).sum()
    ll = -0.5 * torch.matmul(y_train.T, alpha) - logdet - 0.5 * n * np.log(2 * np.pi)
    return ll.squeeze().item()


def optimize_hyperparameters(x_train, y_train, kernel_func, noise=1e-4):
    """
    Optimize hyperparameters using grid search.
    x_train: Training inputs (num_train_samples, num_hyperparameters)
    y_train: Training targets (num_train_samples, 1)

    Returns:
    best_length_scale: Optimized length scale
    best_sigma_f: Optimized signal variance
    """

    if isinstance(x_train, list):
        x_train = torch.tensor(x_train, dtype=torch.float32)
    if isinstance(y_train, list):
        y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    # Grid search
    length_scales = [0.1, 1, 10]
    sigma_fs = [0.1, 1, 10]
    best_ll = -float('inf')
    best_length_scale = None
    best_sigma_f = None
    for ls in length_scales:
        for sf in sigma_fs:
            ll = log_marginal_likelihood(x_train, y_train, kernel_func, ls, sf, noise)
            if ll > best_ll:
                best_ll = ll
                best_length_scale = ls
                best_sigma_f = sf
    return best_length_scale, best_sigma_f


def gaussian_process_predict(x_train, y_train, x_test, kernel_func, length_scale=1.0, sigma_f=1.0, noise=1e-4):
    """
    Perform GP prediction. Return mean and standard deviation of predictions.
    x_train: Training inputs (num_train_samples, num_hyperparameters)
    y_train: Training targets (num_train_samples, 1)
    x_test: Test inputs (num_test_samples, num_hyperparameters)
    kernel_func: Kernel function to use

    Returns:
    mu_s: Predicted means (num_test_samples, 1)
    sigma_s: Predicted standard deviations (num_test_samples, 1)
    """
    if isinstance(x_train, list):
        x_train = torch.tensor(x_train, dtype=torch.float32)
    if isinstance(y_train, list):
        y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    if isinstance(x_test, list):
        x_test = torch.tensor(x_test, dtype=torch.float32)

    n = x_train.shape[0]
    K = kernel_func(x_train, x_train, length_scale, sigma_f) + noise * torch.eye(n, device=x_train.device,
                                                                                 dtype=x_train.dtype)
    K_s = kernel_func(x_train, x_test, length_scale, sigma_f)
    K_ss = kernel_func(x_test, x_test, length_scale, sigma_f)
    # Cholesky decomposition
    try:
        L = torch.linalg.cholesky(K)
    except Exception:
        L = torch.linalg.cholesky(K + 1e-5 * torch.eye(K.shape[0], device=K.device))
    # alpha = K^{-1} y_train
    alpha = torch.cholesky_solve(y_train, L)
    mu_s = K_s.T @ alpha
    # v = L^{-1} K_s
    v = torch.linalg.solve_triangular(L, K_s, upper=False)
    cov_s = K_ss - v.T @ v
    sigma_s = torch.sqrt(torch.diag(cov_s).clamp(min=1e-9)).unsqueeze(1)
    return mu_s, sigma_s
