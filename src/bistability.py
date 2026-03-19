"""
Section 4C: Bistability analysis under ambiguous stimuli.
Measures dwell times and mode-switching rates along the critical boundary.
"""
import numpy as np
import json
import time
from pathlib import Path
from dataclasses import dataclass, asdict

from gibbs_sampler import make_gabor_dictionary, gibbs_sample, generate_stimulus_averaged_pfs
from metrics import susceptibility, lag1_autocorrelation, integrated_autocorrelation_time


@dataclass
class BistabilityResult:
    lam: float
    rho: float
    K: int
    pf1: int
    pf2: int
    mean_dwell_time: float
    dwell_time_sem: float
    mean_switch_rate: float
    switch_rate_sem: float
    frac_mode1: float
    frac_mode2: float
    frac_ambiguous: float
    chi: float
    rho1: float
    tau: float


def detect_modes(samples: np.ndarray, pf1: int, pf2: int, threshold: float = 0.5) -> np.ndarray:
    """
    Classify each timestep as mode 1 (pf1 active), mode 2 (pf2 active), or ambiguous.
    Returns array of labels: 1, 2, or 0 (ambiguous).
    """
    T = samples.shape[0]
    labels = np.zeros(T, dtype=int)
    for t in range(T):
        r1 = samples[t, pf1]
        r2 = samples[t, pf2]
        if r1 > threshold and r2 <= threshold:
            labels[t] = 1
        elif r2 > threshold and r1 <= threshold:
            labels[t] = 2
        else:
            labels[t] = 0  # both on, both off, or ambiguous
    return labels


def compute_dwell_times(labels: np.ndarray) -> tuple[list[int], int]:
    """
    Compute dwell times (consecutive timesteps in same non-ambiguous mode)
    and count mode switches.
    Returns (list of dwell durations, number of switches).
    """
    dwells = []
    switches = 0
    current_mode = 0
    current_duration = 0

    for label in labels:
        if label == 0:
            # Ambiguous: doesn't count as either mode
            continue
        if label == current_mode:
            current_duration += 1
        else:
            if current_mode != 0 and current_duration > 0:
                dwells.append(current_duration)
                if label != 0:
                    switches += 1
            current_mode = label
            current_duration = 1

    # Final dwell
    if current_mode != 0 and current_duration > 0:
        dwells.append(current_duration)

    return dwells, switches


def run_bistability_analysis(
    lambdas: list[float] | None = None,
    rhos: list[float] | None = None,
    n_seeds: int = 10,
    n_sweeps: int = 500,   # longer runs for dwell time statistics
    burn_in: int = 50,
    sigma2: float = 0.1,
    output_dir: str = "../results",
) -> list[BistabilityResult]:
    """
    Run bistability analysis at each (λ, ρ) point.
    Uses averaged-PF stimuli (PF 0 and PF 1 averaged).
    """
    if lambdas is None:
        lambdas = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    if rhos is None:
        rhos = [0.25, 0.5, 1.0, 2.0, 4.0]

    total = len(lambdas) * len(rhos)
    results = []
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Bistability analysis: {total} conditions, {n_seeds} seeds, {n_sweeps} sweeps")
    print()

    t0 = time.time()
    for i, rho in enumerate(rhos):
        D_side = 8
        D = D_side * D_side
        K = max(2, int(rho * D))  # need at least 2 PFs

        W = make_gabor_dictionary(D_side, K, seed=42)

        # Pick the two PFs with highest overlap (most ambiguous when averaged)
        gram = W.T @ W
        np.fill_diagonal(gram, 0)
        flat_idx = np.argmax(gram)
        pf1, pf2 = int(divmod(flat_idx, K)[0]), int(divmod(flat_idx, K)[1])

        for j, lam in enumerate(lambdas):
            idx = i * len(lambdas) + j + 1
            t_start = time.time()

            all_dwells = []
            all_switches = []
            all_frac1 = []
            all_frac2 = []
            all_frac0 = []
            all_chi = []
            all_rho1 = []
            all_tau = []

            for seed in range(n_seeds):
                I = generate_stimulus_averaged_pfs(W, pf1, pf2, sigma2=sigma2, seed=seed + 2000)

                result = gibbs_sample(
                    W=W, I=I, lam=lam, sigma2=sigma2,
                    n_sweeps=n_sweeps, burn_in=burn_in, seed=seed,
                )

                # Mode detection
                labels = detect_modes(result.samples, pf1, pf2)
                dwells, switches = compute_dwell_times(labels)

                if dwells:
                    all_dwells.append(np.mean(dwells))
                else:
                    all_dwells.append(0.0)
                all_switches.append(switches)

                n_total = len(labels)
                all_frac1.append(np.sum(labels == 1) / n_total)
                all_frac2.append(np.sum(labels == 2) / n_total)
                all_frac0.append(np.sum(labels == 0) / n_total)

                all_chi.append(susceptibility(result.activity, K))
                all_rho1.append(lag1_autocorrelation(result.activity))
                all_tau.append(integrated_autocorrelation_time(result.activity))

            def mean_sem(arr):
                a = np.array(arr)
                return float(np.mean(a)), float(np.std(a) / np.sqrt(len(a)))

            dwell_m, dwell_s = mean_sem(all_dwells)
            switch_m, switch_s = mean_sem(all_switches)

            br = BistabilityResult(
                lam=lam, rho=rho, K=K, pf1=pf1, pf2=pf2,
                mean_dwell_time=dwell_m, dwell_time_sem=dwell_s,
                mean_switch_rate=switch_m, switch_rate_sem=switch_s,
                frac_mode1=float(np.mean(all_frac1)),
                frac_mode2=float(np.mean(all_frac2)),
                frac_ambiguous=float(np.mean(all_frac0)),
                chi=float(np.mean(all_chi)),
                rho1=float(np.mean(all_rho1)),
                tau=float(np.mean(all_tau)),
            )
            results.append(br)

            elapsed = time.time() - t_start
            total_elapsed = time.time() - t0
            eta = total_elapsed / idx * (total - idx)
            print(
                f"[{idx:3d}/{total}] ρ={rho:.2f} λ={lam:.3f} K={K} | "
                f"dwell={dwell_m:.1f}±{dwell_s:.1f} switches={switch_m:.1f} "
                f"frac1={br.frac_mode1:.2f} frac2={br.frac_mode2:.2f} ambig={br.frac_ambiguous:.2f} | "
                f"χ={br.chi:.4f} ρ₁={br.rho1:.3f} | "
                f"{elapsed:.1f}s (ETA: {eta:.0f}s)"
            )

    total_time = time.time() - t0
    print(f"\nDone in {total_time:.1f}s")

    json_path = out_path / "bistability_results.json"
    with open(json_path, 'w') as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"Results saved to {json_path}")

    return results


if __name__ == "__main__":
    results = run_bistability_analysis()
