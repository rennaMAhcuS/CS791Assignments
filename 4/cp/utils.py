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


def log_marginal_likelihood(x_train, y_train, kernel_func, length_scale,
                            sigma_f, noise=1e-4, device=None):
    """
    Compute the log-marginal likelihood.
    x_train: Training inputs (num_train_samples, num_hyperparameters)
    y_train: Training targets (num_train_samples, 1)

    Returns:
    log_likelihood: Scalar log-marginal likelihood value
    """
    device = device or x_train.device
    y = y_train.reshape(-1, 1)
    K = kernel_func(x_train, x_train, length_scale=length_scale, sigma_f=sigma_f)
    K = K + (noise * torch.eye(K.shape[0], device=device))
    L = torch.linalg.cholesky(K + 1e-6 * torch.eye(K.shape[0], device=device))
    alpha = torch.cholesky_solve(y, L)
    data_fit = 0.5 * (y.T @ alpha)
    complexity = torch.sum(torch.log(torch.diagonal(L)))
    const = 0.5 * x_train.shape[0] * torch.log(torch.tensor(2.0 * np.pi, device=device))
    log_like = - (data_fit + complexity + const).squeeze()
    return log_like


def optimize_hyperparameters(x_train, y_train, kernel_func, noise=1e-4, device=None):
    """
    Optimize hyperparameters using grid search.
    x_train: Training inputs (num_train_samples, num_hyperparameters)
    y_train: Training targets (num_train_samples, 1)

    Returns:
    best_length_scale: Optimized length scale
    best_sigma_f: Optimized signal variance
    """
    device = device or x_train.device
    ls_grid = torch.tensor([0.2, 0.5, 1.0, 2.0, 5.0], device=device)
    sf_grid = torch.tensor([0.5, 1.0, 2.0], device=device)
    best_val = -1e18
    best_ls, best_sf = 1.0, 1.0
    for ls in ls_grid:
        for sf in sf_grid:
            val = log_marginal_likelihood(x_train, y_train, kernel_func,
                                          ls.item(), sf.item(), noise=noise,
                                          device=device)
            if val.item() > best_val:
                best_val = val.item()
                best_ls, best_sf = ls.item(), sf.item()
    return best_ls, best_sf


def gaussian_process_predict(x_train, y_train, x_test, kernel_func,
                             length_scale=1.0, sigma_f=1.0, noise=1e-4,
                             device=None):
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
    device = device or x_train.device
    y = y_train.reshape(-1, 1)
    K = kernel_func(x_train, x_train, length_scale=length_scale, sigma_f=sigma_f)
    K = K + (noise * torch.eye(K.shape[0], device=device))
    Ks = kernel_func(x_train, x_test, length_scale=length_scale, sigma_f=sigma_f)
    Kss = kernel_func(x_test, x_test, length_scale=length_scale, sigma_f=sigma_f)

    L = torch.linalg.cholesky(K + 1e-6 * torch.eye(K.shape[0], device=device))
    alpha = torch.cholesky_solve(y, L)
    mu_s = Ks.T @ alpha
    v = torch.cholesky_solve(Ks, L)
    cov_s = Kss - Ks.T @ v
    sigma_s = torch.sqrt(torch.clamp(torch.diagonal(cov_s, 0), min=1e-12)).reshape(-1, 1)
    return mu_s, sigma_s
