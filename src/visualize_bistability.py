"""
Visualize bistability results: dwell times, switching rates, and their
relationship to the critical boundary.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path


def load_results(results_dir: str = "../results") -> tuple:
    with open(Path(results_dir) / "bistability_results.json") as f:
        bist = json.load(f)
    with open(Path(results_dir) / "mean_field_predictions.json") as f:
        mf = json.load(f)
    return bist, mf


def plot_bistability(results_dir: str = "../results", output_dir: str = "../results/figures"):
    bist, mf = load_results(results_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    lambdas = sorted(set(r['lam'] for r in bist))
    rhos = sorted(set(r['rho'] for r in bist))
    lookup = {(r['lam'], r['rho']): r for r in bist}

    # Build grids
    n_rho, n_lam = len(rhos), len(lambdas)
    dwell_grid = np.zeros((n_rho, n_lam))
    switch_grid = np.zeros((n_rho, n_lam))
    chi_grid = np.zeros((n_rho, n_lam))

    for i, rho in enumerate(rhos):
        for j, lam in enumerate(lambdas):
            r = lookup.get((lam, rho))
            if r:
                dwell_grid[i, j] = r['mean_dwell_time']
                switch_grid[i, j] = r['mean_switch_rate']
                chi_grid[i, j] = r['chi']

    lam_labels = [f"{l:.3f}" for l in lambdas]
    rho_labels = [f"{r:.2f}" for r in rhos]

    # --- Figure 1: Dwell Time Heatmap ---
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(dwell_grid, aspect='auto', origin='lower', cmap='viridis',
                   extent=[-0.5, n_lam-0.5, -0.5, n_rho-0.5])
    ax.set_xticks(range(n_lam))
    ax.set_xticklabels(lam_labels, rotation=45)
    ax.set_yticks(range(n_rho))
    ax.set_yticklabels(rho_labels)
    ax.set_xlabel('Sparsity λ')
    ax.set_ylabel('Overcompleteness ρ = K/D')
    ax.set_title('Mean Dwell Time (sweeps per mode)')
    plt.colorbar(im, ax=ax, label='Dwell time')

    # Mark peak dwell per ρ
    for i in range(n_rho):
        j_peak = np.argmax(dwell_grid[i, :])
        ax.plot(j_peak, i, 'r*', markersize=14)

    plt.tight_layout()
    fig.savefig(out / 'dwell_time_heatmap.png', dpi=150)
    plt.close(fig)
    print("Saved dwell_time_heatmap.png")

    # --- Figure 2: Dwell Time vs χ (the key prediction) ---
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.plasma(np.linspace(0, 1, n_rho))
    for i, rho in enumerate(rhos):
        chis = [chi_grid[i, j] for j in range(n_lam)]
        dwells = [dwell_grid[i, j] for j in range(n_lam)]
        ax.plot(chis, dwells, 'o-', color=colors[i], label=f'ρ={rho:.2f}', markersize=6)

    ax.set_xlabel('Susceptibility χ')
    ax.set_ylabel('Mean Dwell Time (sweeps)')
    ax.set_title('Dwell Time vs Susceptibility\n(Prediction: dwell peaks near critical boundary)')
    ax.legend()
    plt.tight_layout()
    fig.savefig(out / 'dwell_vs_susceptibility.png', dpi=150)
    plt.close(fig)
    print("Saved dwell_vs_susceptibility.png")

    # --- Figure 3: 1D Slices — Dwell + Switch + χ for each ρ ---
    fig, axes = plt.subplots(len(rhos), 3, figsize=(15, 3.5 * len(rhos)))
    if len(rhos) == 1:
        axes = axes.reshape(1, -1)

    for i, rho in enumerate(rhos):
        dwells = [lookup[(lam, rho)]['mean_dwell_time'] for lam in lambdas]
        dwell_sems = [lookup[(lam, rho)]['dwell_time_sem'] for lam in lambdas]
        switches = [lookup[(lam, rho)]['mean_switch_rate'] for lam in lambdas]
        chis = [lookup[(lam, rho)]['chi'] for lam in lambdas]

        axes[i, 0].errorbar(lambdas, dwells, yerr=dwell_sems, fmt='o-', color='green', capsize=3)
        axes[i, 0].set_xlabel('λ')
        axes[i, 0].set_ylabel('Dwell Time')
        axes[i, 0].set_title(f'ρ={rho:.2f}: Dwell Time')
        axes[i, 0].set_xscale('log')

        axes[i, 1].plot(lambdas, switches, 's-', color='orange')
        axes[i, 1].set_xlabel('λ')
        axes[i, 1].set_ylabel('Switches')
        axes[i, 1].set_title(f'ρ={rho:.2f}: Mode Switches')
        axes[i, 1].set_xscale('log')

        axes[i, 2].plot(lambdas, chis, '^-', color='red')
        axes[i, 2].set_xlabel('λ')
        axes[i, 2].set_ylabel('χ')
        axes[i, 2].set_title(f'ρ={rho:.2f}: Susceptibility')
        axes[i, 2].set_xscale('log')

        # Add MF prediction
        mf_lam = mf.get(str(rho), mf.get(rho))
        if mf_lam and not np.isnan(mf_lam):
            for ax in axes[i]:
                ax.axvline(x=mf_lam, color='cyan', linestyle='--', alpha=0.5)

    plt.suptitle('Bistability Analysis: Dwell Time, Switching, and Susceptibility', fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(out / 'bistability_slices.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved bistability_slices.png")

    # --- Figure 4: Mode occupancy ---
    fig, axes = plt.subplots(1, len(rhos), figsize=(4 * len(rhos), 4), sharey=True)
    if len(rhos) == 1:
        axes = [axes]
    for i, rho in enumerate(rhos):
        frac1 = [lookup[(lam, rho)]['frac_mode1'] for lam in lambdas]
        frac2 = [lookup[(lam, rho)]['frac_mode2'] for lam in lambdas]
        frac0 = [lookup[(lam, rho)]['frac_ambiguous'] for lam in lambdas]

        axes[i].stackplot(lambdas, frac1, frac2, frac0,
                         labels=['Mode 1', 'Mode 2', 'Ambiguous'],
                         colors=['#2196F3', '#FF5722', '#CCCCCC'], alpha=0.8)
        axes[i].set_xlabel('λ')
        axes[i].set_title(f'ρ={rho:.2f}')
        axes[i].set_xscale('log')
        if i == 0:
            axes[i].set_ylabel('Fraction of time')
            axes[i].legend(loc='center left', fontsize=8)

    plt.suptitle('Mode Occupancy Under Ambiguous Stimuli', fontsize=14)
    plt.tight_layout()
    fig.savefig(out / 'mode_occupancy.png', dpi=150)
    plt.close(fig)
    print("Saved mode_occupancy.png")

    print(f"\nAll bistability figures saved to {out}/")


if __name__ == "__main__":
    plot_bistability()
