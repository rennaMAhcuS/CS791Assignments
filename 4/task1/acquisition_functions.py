from torch.distributions.normal import Normal


def expected_improvement(mu, sigma, f_best, xi=0.01):
    """
    Compute the Expected Improvement acquisition function.
    mu: Predicted means (num_test_samples, 1)
    sigma: Predicted standard deviations (num_test_samples, 1)
    f_best: Best observed function value
    
    Returns:
    ei: Expected Improvement values (num_test_samples, 1)
    """
    sigma = sigma.clamp(min=1e-9)
    normal = Normal(0, 1)
    z = (mu - f_best - xi) / sigma
    ei = (mu - f_best - xi) * normal.cdf(z) + sigma * normal.log_prob(z).exp()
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
    sigma = sigma.clamp(min=1e-9)
    normal = Normal(0, 1)
    z = (mu - f_best - xi) / sigma
    pi = normal.cdf(z)
    return pi
