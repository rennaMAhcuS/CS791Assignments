import torch


def rbf_kernel(x1, x2, length_scale=1.0, sigma_f=1.0):
    """Compute the RBF (Gaussian) kernel."""
    # ensure float dtype and same device
    x1 = x1.float()
    x2 = x2.float()
    device = x1.device

    x1_sq = (x1**2).sum(dim=1, keepdim=True)
    x2_sq = (x2**2).sum(dim=1, keepdim=True).T
    d2 = torch.clamp(x1_sq + x2_sq - 2.0 * x1 @ x2.T, min=0.0)
    ls2 = (length_scale**2) + 1e-12
    k = (sigma_f**2) * torch.exp(-0.5 * d2 / ls2).to(device=device)
    return k


def matern_kernel(x1, x2, length_scale=1.0, sigma_f=1.0, nu=1.5):
    """Compute the Matern kernel (ν = 1.5 implemented)."""
    if abs(nu - 1.5) > 1e-8:
        raise NotImplementedError("Only ν=1.5 is required/implemented.")
    x1 = x1.float()
    x2 = x2.float()
    device = x1.device

    x1_sq = (x1**2).sum(dim=1, keepdim=True)
    x2_sq = (x2**2).sum(dim=1, keepdim=True).T
    d2 = torch.clamp(x1_sq + x2_sq - 2.0 * x1 @ x2.T, min=0.0)
    d = torch.sqrt(d2 + 1e-12)
    t = torch.sqrt(torch.tensor(3.0, device=device)) * d / (length_scale + 1e-12)
    k = (sigma_f**2) * (1.0 + t) * torch.exp(-t)
    return k


def rational_quadratic_kernel(x1, x2, length_scale=1.0, sigma_f=1.0, alpha=1.0):
    """Compute the Rational Quadratic kernel."""
    x1 = x1.float()
    x2 = x2.float()
    device = x1.device

    x1_sq = (x1**2).sum(dim=1, keepdim=True)
    x2_sq = (x2**2).sum(dim=1, keepdim=True).T
    d2 = torch.clamp(x1_sq + x2_sq - 2.0 * x1 @ x2.T, min=0.0)
    base = 1.0 + d2 / (2.0 * alpha * (length_scale**2) + 1e-12)
    k = (sigma_f**2) * (base ** (-alpha))
    return k
