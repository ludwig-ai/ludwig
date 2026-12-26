import torch


def squared_percentage_errors(targets: torch.Tensor, predictions: torch.Tensor) -> torch.Tensor:
    """Squared percentage error of each value.

    Bad predictions can lead to arbitrarily large values, especially if targets are very close to zero. We return a large
    value instead of inf when targets are zero.
    """
    epsilon = 1e-4
    # add epsilon if targets are zero to avoid division by zero
    denominator = targets + epsilon * (targets == 0).float()
    return ((targets - predictions).float() / denominator) ** 2


def rmspe_loss(targets: torch.Tensor, predictions: torch.Tensor) -> torch.Tensor:
    """Root mean square percentage error."""
    return torch.sqrt(torch.mean(squared_percentage_errors(targets, predictions)))


def mean_confidence_penalty(probabilities: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Mean of 1 - entropy / max_entropy over all samples: 0 for uniform, 1 for one-hot probabilities.

    The last dimension of the probabilities holds the classes.
    """
    max_entropy = torch.log(torch.tensor(num_classes))
    # clipping needed for avoiding log(0) = -inf
    entropy = -torch.sum(probabilities * torch.log(torch.clamp(probabilities, 1e-10, 1)), dim=-1)
    penalty = (max_entropy - entropy) / max_entropy
    return torch.mean(penalty)
