import torch
from torch.distributions.normal import Normal


def expected_improvement(mu, sigma, f_best, xi=0.01):
    """
    Compute the Expected Improvement acquisition function.
    mu: Predicted means (num_test_samples, 1) - tensor
    sigma: Predicted standard deviations (num_test_samples, 1) - tensor
    f_best: Best observed function value (float or tensor)
    Returns:
    ei: Expected Improvement values (num_test_samples, 1)
    """
    device = mu.device
    dtype = mu.dtype
    eps = 1e-12

    sigma = torch.clamp(sigma.to(device=device, dtype=dtype), min=eps)
    if not torch.is_tensor(f_best):
        f_best_t = torch.tensor(f_best, device=device, dtype=dtype)
    else:
        f_best_t = f_best.to(device=device, dtype=dtype)

    improvement = mu.to(device=device, dtype=dtype) - f_best_t - xi
    z = improvement / sigma
    std_normal = Normal(loc=torch.zeros_like(mu), scale=torch.ones_like(mu))
    ei = improvement * std_normal.cdf(z) + sigma * torch.exp(std_normal.log_prob(z))
    ei = torch.clamp(ei, min=0.0)
    return ei


def probability_of_improvement(mu, sigma, f_best, xi=0.01):
    """
    Compute the Probability of Improvement acquisition function.
    mu: Predicted means (num_test_samples, 1)
    sigma: Predicted standard deviations (num_test_samples, 1)
    f_best: Best observed function value
    xi: Exploration-exploitation trade-off parameter

    Returns:
    pi: Probability of Improvement values (num_test_samples, 1)
    """
    device = mu.device
    dtype = mu.dtype
    eps = 1e-12

    sigma = torch.clamp(sigma.to(device=device, dtype=dtype), min=eps)
    if not torch.is_tensor(f_best):
        f_best_t = torch.tensor(f_best, device=device, dtype=dtype)
    else:
        f_best_t = f_best.to(device=device, dtype=dtype)

    z = (mu.to(device=device, dtype=dtype) - f_best_t - xi) / sigma
    std_normal = Normal(loc=torch.zeros_like(mu), scale=torch.ones_like(mu))
    pi = std_normal.cdf(z)
    return pi
