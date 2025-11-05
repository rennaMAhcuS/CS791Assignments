import torch


def rbf_kernel(x1, x2, length_scale=1.0, sigma_f=1.0):
    """Compute the RBF (Gaussian) kernel."""
    if isinstance(x1, list):
        x1 = torch.tensor(x1, dtype=torch.float32)
    if isinstance(x2, list):
        x2 = torch.tensor(x2, dtype=torch.float32)
    dist_sq = torch.cdist(x1 / length_scale, x2 / length_scale, p=2).pow(2)
    return (sigma_f ** 2) * torch.exp(-0.5 * dist_sq)


def matern_kernel(x1, x2, length_scale=1.0, sigma_f=1.0, nu=1.5):
    """Compute the Matern kernel (ν = 1.5)."""
    if isinstance(x1, list):
        x1 = torch.tensor(x1, dtype=torch.float32)
    if isinstance(x2, list):
        x2 = torch.tensor(x2, dtype=torch.float32)
    d = torch.cdist(x1, x2, p=2)
    sqrt3 = torch.sqrt(torch.tensor(3.0, device=d.device))
    term = sqrt3 * d / length_scale
    return (sigma_f ** 2) * (1.0 + term) * torch.exp(-term)


def rational_quadratic_kernel(x1, x2, length_scale=1.0, sigma_f=1.0, alpha=1.0):
    """Compute the Rational Quadratic kernel."""
    if isinstance(x1, list):
        x1 = torch.tensor(x1, dtype=torch.float32)
    if isinstance(x2, list):
        x2 = torch.tensor(x2, dtype=torch.float32)
    dist_sq = torch.cdist(x1, x2, p=2).pow(2)
    return (sigma_f ** 2) * (1.0 + dist_sq / (2.0 * alpha * (length_scale ** 2))) ** (-alpha)
