"""
Full criticality mapping experiment.
Sweeps (λ, ρ) space, computes all metrics, generates phase diagram.
"""
import numpy as np
import json
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

from gibbs_sampler import make_gabor_dictionary, gibbs_sample, generate_stimulus_single_pf
from metrics import (
    susceptibility, lag1_autocorrelation, integrated_autocorrelation_time,
    mean_field_critical_lambda, shuffle_control,
)


@dataclass
class ConditionResult:
    lam: float
    rho: float
    K: int
    D: int
    chi_mean: float
    chi_sem: float
    tau_mean: float
    tau_sem: float
    rho1_mean: float
    rho1_sem: float
    mse_final_mean: float
    mse_final_sem: float
    shuffle_rho1_mean: float
    mean_activity: float
    mf_critical_lambda: float


def run_single_condition(
    lam: float,
    rho: float,
    D_side: int = 8,
    sigma2: float = 0.1,
    n_sweeps: int = 200,
    burn_in: int = 20,
    n_seeds: int = 10,
    dict_seed: int = 42,
) -> ConditionResult:
    """Run all seeds for one (λ, ρ) condition."""
    D = D_side * D_side
    K = max(1, int(rho * D))

    W = make_gabor_dictionary(D_side, K, seed=dict_seed)
    mf_lam_star = mean_field_critical_lambda(W, sigma2)

    chis, taus, rho1s, mses, shuffle_rho1s, mean_acts = [], [], [], [], [], []

    for seed in range(n_seeds):
        # Use a single-PF stimulus (PF 0)
        I = generate_stimulus_single_pf(W, pf_idx=0, sigma2=sigma2, seed=seed + 1000)

        result = gibbs_sample(
            W=W, I=I, lam=lam, sigma2=sigma2,
            n_sweeps=n_sweeps, burn_in=burn_in, seed=seed,
        )

        chis.append(susceptibility(result.activity, K))
        taus.append(integrated_autocorrelation_time(result.activity))
        rho1s.append(lag1_autocorrelation(result.activity))
        mses.append(result.mse_trace[-1] if len(result.mse_trace) > 0 else float('nan'))
        shuffle_rho1s.append(shuffle_control(result.activity))
        mean_acts.append(np.mean(result.activity))

    def mean_sem(arr):
        a = np.array(arr)
        return float(np.mean(a)), float(np.std(a) / np.sqrt(len(a)))

    chi_m, chi_s = mean_sem(chis)
    tau_m, tau_s = mean_sem(taus)
    rho1_m, rho1_s = mean_sem(rho1s)
    mse_m, mse_s = mean_sem(mses)

    return ConditionResult(
        lam=lam, rho=rho, K=K, D=D,
        chi_mean=chi_m, chi_sem=chi_s,
        tau_mean=tau_m, tau_sem=tau_s,
        rho1_mean=rho1_m, rho1_sem=rho1_s,
        mse_final_mean=mse_m, mse_final_sem=mse_s,
        shuffle_rho1_mean=float(np.mean(shuffle_rho1s)),
        mean_activity=float(np.mean(mean_acts)),
        mf_critical_lambda=mf_lam_star,
    )


def run_full_sweep(
    lambdas: Optional[list] = None,
    rhos: Optional[list] = None,
    n_seeds: int = 10,
    n_sweeps: int = 200,
    burn_in: int = 20,
    sigma2: float = 0.1,
    output_dir: str = "../results",
) -> list[ConditionResult]:
    """
    Run the full (λ, ρ) sweep.
    """
    if lambdas is None:
        lambdas = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30]
    if rhos is None:
        rhos = [0.25, 0.5, 1.0, 2.0, 4.0]

    total = len(lambdas) * len(rhos)
    results = []
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Running {total} conditions ({len(lambdas)} λ × {len(rhos)} ρ) × {n_seeds} seeds = {total * n_seeds} runs")
    print(f"Sweeps per run: {n_sweeps} (burn-in: {burn_in})")
    print()

    t0 = time.time()
    for i, rho in enumerate(rhos):
        for j, lam in enumerate(lambdas):
            idx = i * len(lambdas) + j + 1
            t_start = time.time()

            result = run_single_condition(
                lam=lam, rho=rho, sigma2=sigma2,
                n_sweeps=n_sweeps, burn_in=burn_in, n_seeds=n_seeds,
            )
            results.append(result)

            elapsed = time.time() - t_start
            total_elapsed = time.time() - t0
            eta = total_elapsed / idx * (total - idx)
            print(
                f"[{idx:3d}/{total}] ρ={rho:.2f} λ={lam:.3f} | "
                f"χ={result.chi_mean:.4f} τ={result.tau_mean:.2f} ρ₁={result.rho1_mean:.4f} "
                f"MSE={result.mse_final_mean:.4f} | "
                f"{elapsed:.1f}s (ETA: {eta:.0f}s)"
            )

    total_time = time.time() - t0
    print(f"\nDone in {total_time:.1f}s")

    # Save results
    results_json = [asdict(r) for r in results]
    json_path = out_path / "sweep_results.json"
    with open(json_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    print(f"Results saved to {json_path}")

    # Save mean-field predictions separately
    mf_predictions = {}
    for r in results:
        if r.rho not in mf_predictions:
            mf_predictions[r.rho] = r.mf_critical_lambda
    mf_path = out_path / "mean_field_predictions.json"
    with open(mf_path, 'w') as f:
        json.dump(mf_predictions, f, indent=2)
    print(f"Mean-field predictions saved to {mf_path}")

    return results


if __name__ == "__main__":
    results = run_full_sweep()
