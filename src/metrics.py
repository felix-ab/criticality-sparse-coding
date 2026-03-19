"""
Criticality metrics for population activity time series.
"""
import numpy as np


def susceptibility(activity: np.ndarray, K: int) -> float:
    """χ = Var(A_t) / K"""
    return float(np.var(activity) / K)


def lag1_autocorrelation(activity: np.ndarray) -> float:
    """ρ₁ = Cov(A_{t+1}, A_t) / Var(A_t)"""
    var = np.var(activity)
    if var < 1e-12:
        return 0.0
    a = activity[:-1]
    b = activity[1:]
    cov = np.mean((a - np.mean(a)) * (b - np.mean(b)))
    return float(cov / var)


def integrated_autocorrelation_time(activity: np.ndarray, cutoff: float = 0.05) -> float:
    """
    τ = Σ_ℓ C(ℓ)/C(0) until C(ℓ)/C(0) < cutoff.
    Measures how many sweeps until the chain decorrelates.
    """
    n = len(activity)
    if n < 10:
        return 0.0
    a = activity - np.mean(activity)
    c0 = np.mean(a * a)
    if c0 < 1e-12:
        return 0.0

    tau = 1.0  # C(0)/C(0) = 1
    max_lag = min(n // 2, 500)
    for lag in range(1, max_lag):
        c_lag = np.mean(a[:n - lag] * a[lag:])
        ratio = c_lag / c0
        if ratio < cutoff:
            break
        tau += ratio
    return float(tau)


def mean_field_critical_lambda(W: np.ndarray, sigma2: float = 0.1) -> float:
    """
    Predict the critical λ* from the dictionary W alone.
    
    The paramagnetic fixed point destabilizes when:
        λ(1-λ) · λ_max(W^T W) / σ² ≈ 1
    
    Solving for λ:
        λ* = 0.5 * (1 - sqrt(1 - 4σ²/λ_max))
    
    Returns λ* (the smaller root, relevant for sparse priors).
    """
    gram = W.T @ W
    eigvals = np.linalg.eigvalsh(gram)
    lam_max = float(eigvals[-1])

    discriminant = 1.0 - 4.0 * sigma2 / lam_max
    if discriminant < 0:
        # No real root: system is always subcritical for this W
        return float('nan')

    return 0.5 * (1.0 - np.sqrt(discriminant))


def shuffle_control(activity: np.ndarray) -> float:
    """
    Destroy temporal structure by shuffling, then compute ρ₁.
    Should collapse to ~0 if metrics reflect genuine dynamics.
    """
    shuffled = activity.copy()
    np.random.shuffle(shuffled)
    return lag1_autocorrelation(shuffled)
