import torch
import torch.nn as nn
from typing import Tuple

def cox_partial_likelihood_loss(logits: torch.Tensor, status: torch.Tensor, surv_time: torch.Tensor) -> torch.Tensor:
    """
    Computes the Negative Log-Partial Likelihood for Cox Proportional Hazards Model.
    
    Formula:
        Loss = - 1/N_events * sum_{i: E_i=1} ( h_i - log( sum_{j: T_j >= T_i} exp(h_j) ) )
    
    Args:
        logits (Batch, 1): Predicted log-hazard ratios.
        status (Batch, 1): Event indicator (1=Event, 0=Censored).
        surv_time (Batch, 1): Time to event or censoring.
        
    Returns:
        Scalar loss.
    """
    # 1. Sort Batch by Survival Time (Descending)
    # T_0 > T_1 > ... > T_N
    # Risk Set R_i includes all j such that T_j >= T_i (i.e., indices 0 to i)
    
    surv_time = surv_time.view(-1)
    status = status.view(-1)
    logits = logits.view(-1)
    
    sorted_times, sort_idx = torch.sort(surv_time, descending=True)
    sorted_logits = logits[sort_idx]
    sorted_status = status[sort_idx]
    
    # 2. Compute Log-Sum-Exp of Risk Sets
    # Exponentiate logits
    exp_logits = torch.exp(sorted_logits)
    
    # Cumulative Sum (Prefix Sum)
    # cumsum[i] = sum(exp_logits[0]...exp_logits[i])
    # Which corresponds to sum_{j: T_j >= T_i} exp(h_j)
    risk_score_sum = torch.cumsum(exp_logits, dim=0)
    
    # Log of the sum
    log_risk = torch.log(risk_score_sum)
    
    # 3. Compute Negative Log-Likelihood
    # Only for uncensored events
    uncensored_likelihood = sorted_logits - log_risk
    censored_likelihood = uncensored_likelihood * sorted_status
    
    # Sum and Normalize
    num_events = torch.sum(sorted_status)
    
    # Handle case with no events in batch
    if num_events == 0:
        return torch.tensor(0.0, requires_grad=True, device=logits.device)
        
    loss = -torch.sum(censored_likelihood) / num_events
    
    return loss
