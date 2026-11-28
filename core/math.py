import torch
import torch.nn.functional as F
from typing import Tuple

def parallel_associative_scan_exact(A_elements: torch.Tensor, B_elements: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Autograd-safe parallel prefix sum.
    Rule: (A_prev, B_prev) ⊗ (A_curr, B_curr) = (A_curr * A_prev, B_curr + A_curr * B_prev)
    """
    T = A_elements.size(1)
    # math.ceil is safer for non-power-of-2 sequence lengths
    import math
    num_steps = int(math.ceil(math.log2(T)))
    
    A_star = A_elements
    B_star = B_elements
    
    for i in range(num_steps):
        step = 2 ** i
        # Shift tensors to the right by 'step' (pad left, slice right)
        A_prev = F.pad(A_star[:, :-step, :], (0, 0, step, 0), value=1.0)
        B_prev = F.pad(B_star[:, :-step, :], (0, 0, step, 0), value=0.0)
        
        # Out-of-place updates to satisfy PyTorch Autograd
        B_star = B_star + A_star * B_prev
        A_star = A_star * A_prev
        
    return A_star, B_star

def log_space_discretization(A_log: torch.Tensor, dt: torch.Tensor, B: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable log-space SSM discretization."""
    A = -torch.exp(A_log)
    A_bar = torch.exp(A * dt)
    B_bar = ((A_bar - 1.0) / A) * B
    return A_bar, B_bar