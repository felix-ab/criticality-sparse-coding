"""
Generate phase diagram heatmaps and analysis plots from sweep results.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path


def load_results(results_dir: str = "../results") -> tuple:
    """Load sweep results and mean-field predictions."""
    rdir = Path(results_dir)
    with open(rdir / "sweep_results.json") as f:
        results = json.load(f)
    with open(rdir / "mean_field_predictions.json") as f:
        mf_preds = json.load(f)
    return results, mf_preds


def build_grid(results: list) -> tuple:
    """Reshape results into 2D grids for heatmapping."""
    lambdas = sorted(set(r['lam'] for r in results))
    rhos = sorted(set(r['rho'] for r in results))

    # Build lookup
    lookup = {(r['lam'], r['rho']): r for r in results}

    n_rho, n_lam = len(rhos), len(lambdas)
    chi_grid = np.zeros((n_rho, n_lam))
    tau_grid = np.zeros((n_rho, n_lam))
    rho1_grid = np.zeros((n_rho, n_lam))
    mse_grid = np.zeros((n_rho, n_lam))
    shuffle_grid = np.zeros((n_rho, n_lam))

    for i, rho in enumerate(rhos):
        for j, lam in enumerate(lambdas):
            r = lookup.get((lam, rho))
            if r:
                chi_grid[i, j] = r['chi_mean']
                tau_grid[i, j] = r['tau_mean']
                rho1_grid[i, j] = r['rho1_mean']
                mse_grid[i, j] = r['mse_final_mean']
                shuffle_grid[i, j] = r['shuffle_rho1_mean']

    return lambdas, rhos, chi_grid, tau_grid, rho1_grid, mse_grid, shuffle_grid


def plot_phase_diagrams(results_dir: str = "../results", output_dir: str = "../results/figures"):
    """Generate all phase diagram figures."""
    results, mf_preds = load_results(results_dir)
    lambdas, rhos, chi_grid, tau_grid, rho1_grid, mse_grid, shuffle_grid = build_grid(results)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    lam_labels = [f"{l:.3f}" for l in lambdas]
    rho_labels = [f"{r:.2f}" for r in rhos]

    # Extract mean-field critical lambdas for overlay
    mf_rhos = []
    mf_lams = []
    for rho_str, lam_star in mf_preds.items():
        if lam_star is not None and not (isinstance(lam_star, float) and np.isnan(lam_star)):
            mf_rhos.append(float(rho_str))
            mf_lams.append(lam_star)

    # Convert mean-field predictions to grid coordinates for overlay
    mf_rho_idx = [rhos.index(r) if r in rhos else None for r in mf_rhos]
    mf_lam_coord = []
    for lam_star in mf_lams:
        # Find position in lambda axis (interpolated)
        pos = np.interp(lam_star, lambdas, range(len(lambdas)))
        mf_lam_coord.append(pos)

    # --- Figure 1: Susceptibility χ ---
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(chi_grid, aspect='auto', origin='lower', cmap='hot',
                   extent=[-0.5, len(lambdas)-0.5, -0.5, len(rhos)-0.5])
    ax.set_xticks(range(len(lambdas)))
    ax.set_xticklabels(lam_labels, rotation=45)
    ax.set_yticks(range(len(rhos)))
    ax.set_yticklabels(rho_labels)
    ax.set_xlabel('Sparsity λ')
    ax.set_ylabel('Overcompleteness ρ = K/D')
    ax.set_title('Susceptibility χ = Var(A_t)/K')
    plt.colorbar(im, ax=ax, label='χ')

    # Overlay mean-field prediction
    valid = [(r, l) for r, l in zip(mf_rho_idx, mf_lam_coord) if r is not None]
    if valid:
        ax.plot([l for _, l in valid], [r for r, _ in valid],
                'c--o', linewidth=2, markersize=6, label='Mean-field λ*')
        ax.legend(loc='upper right')

    # Mark empirical χ peak per ρ
    for i in range(len(rhos)):
        j_peak = np.argmax(chi_grid[i, :])
        ax.plot(j_peak, i, 'w*', markersize=12)

    plt.tight_layout()
    fig.savefig(out / 'susceptibility_heatmap.png', dpi=150)
    plt.close(fig)
    print(f"Saved susceptibility_heatmap.png")

    # --- Figure 2: Autocorrelation time τ ---
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(tau_grid, aspect='auto', origin='lower', cmap='hot',
                   extent=[-0.5, len(lambdas)-0.5, -0.5, len(rhos)-0.5])
    ax.set_xticks(range(len(lambdas)))
    ax.set_xticklabels(lam_labels, rotation=45)
    ax.set_yticks(range(len(rhos)))
    ax.set_yticklabels(rho_labels)
    ax.set_xlabel('Sparsity λ')
    ax.set_ylabel('Overcompleteness ρ = K/D')
    ax.set_title('Integrated Autocorrelation Time τ')
    plt.colorbar(im, ax=ax, label='τ')

    if valid:
        ax.plot([l for _, l in valid], [r for r, _ in valid],
                'c--o', linewidth=2, markersize=6, label='Mean-field λ*')
        ax.legend(loc='upper right')

    plt.tight_layout()
    fig.savefig(out / 'autocorrelation_time_heatmap.png', dpi=150)
    plt.close(fig)
    print(f"Saved autocorrelation_time_heatmap.png")

    # --- Figure 3: Lag-1 autocorrelation ρ₁ ---
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(rho1_grid, aspect='auto', origin='lower', cmap='RdYlBu_r',
                   extent=[-0.5, len(lambdas)-0.5, -0.5, len(rhos)-0.5],
                   vmin=0, vmax=1)
    ax.set_xticks(range(len(lambdas)))
    ax.set_xticklabels(lam_labels, rotation=45)
    ax.set_yticks(range(len(rhos)))
    ax.set_yticklabels(rho_labels)
    ax.set_xlabel('Sparsity λ')
    ax.set_ylabel('Overcompleteness ρ = K/D')
    ax.set_title('Lag-1 Autocorrelation ρ₁')
    plt.colorbar(im, ax=ax, label='ρ₁')

    if valid:
        ax.plot([l for _, l in valid], [r for r, _ in valid],
                'k--o', linewidth=2, markersize=6, label='Mean-field λ*')
        ax.legend(loc='upper right')

    plt.tight_layout()
    fig.savefig(out / 'lag1_autocorrelation_heatmap.png', dpi=150)
    plt.close(fig)
    print(f"Saved lag1_autocorrelation_heatmap.png")

    # --- Figure 4: Shuffle control ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax1, ax2 = axes
    im1 = ax1.imshow(rho1_grid, aspect='auto', origin='lower', cmap='RdYlBu_r',
                     extent=[-0.5, len(lambdas)-0.5, -0.5, len(rhos)-0.5], vmin=0, vmax=1)
    ax1.set_title('ρ₁ (real)')
    ax1.set_xticks(range(len(lambdas)))
    ax1.set_xticklabels(lam_labels, rotation=45)
    ax1.set_yticks(range(len(rhos)))
    ax1.set_yticklabels(rho_labels)
    plt.colorbar(im1, ax=ax1)

    im2 = ax2.imshow(shuffle_grid, aspect='auto', origin='lower', cmap='RdYlBu_r',
                     extent=[-0.5, len(lambdas)-0.5, -0.5, len(rhos)-0.5], vmin=0, vmax=1)
    ax2.set_title('ρ₁ (shuffled control)')
    ax2.set_xticks(range(len(lambdas)))
    ax2.set_xticklabels(lam_labels, rotation=45)
    ax2.set_yticks(range(len(rhos)))
    ax2.set_yticklabels(rho_labels)
    plt.colorbar(im2, ax=ax2)

    plt.tight_layout()
    fig.savefig(out / 'shuffle_control.png', dpi=150)
    plt.close(fig)
    print(f"Saved shuffle_control.png")

    # --- Figure 5: 1D slices at ρ=1.0 ---
    if 1.0 in rhos:
        rho_idx = rhos.index(1.0)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        axes[0, 0].errorbar(lambdas, chi_grid[rho_idx, :], fmt='o-', color='red')
        axes[0, 0].set_xlabel('λ')
        axes[0, 0].set_ylabel('χ')
        axes[0, 0].set_title('Susceptibility (ρ=1.0)')
        axes[0, 0].set_xscale('log')

        axes[0, 1].errorbar(lambdas, tau_grid[rho_idx, :], fmt='s-', color='blue')
        axes[0, 1].set_xlabel('λ')
        axes[0, 1].set_ylabel('τ')
        axes[0, 1].set_title('Autocorrelation Time (ρ=1.0)')
        axes[0, 1].set_xscale('log')

        axes[1, 0].errorbar(lambdas, rho1_grid[rho_idx, :], fmt='^-', color='green')
        axes[1, 0].set_xlabel('λ')
        axes[1, 0].set_ylabel('ρ₁')
        axes[1, 0].set_title('Lag-1 Autocorrelation (ρ=1.0)')
        axes[1, 0].set_xscale('log')
        axes[1, 0].axhline(y=0.9, color='gray', linestyle=':', alpha=0.5, label='ρ₁=0.9')
        axes[1, 0].legend()

        axes[1, 1].errorbar(lambdas, mse_grid[rho_idx, :], fmt='d-', color='purple')
        axes[1, 1].set_xlabel('λ')
        axes[1, 1].set_ylabel('MSE')
        axes[1, 1].set_title('Reconstruction MSE (ρ=1.0)')
        axes[1, 1].set_xscale('log')

        # Add mean-field prediction vertical line
        if 1.0 in [float(k) for k in mf_preds]:
            mf_lam = mf_preds.get(1.0, mf_preds.get('1.0'))
            if mf_lam and not np.isnan(mf_lam):
                for ax in axes.flat:
                    ax.axvline(x=mf_lam, color='cyan', linestyle='--', alpha=0.7, label=f'MF λ*={mf_lam:.3f}')
                axes[0, 0].legend()

        plt.suptitle('1D Sweep at ρ = 1.0 (K = D = 64)', fontsize=14)
        plt.tight_layout()
        fig.savefig(out / 'rho1_slices.png', dpi=150)
        plt.close(fig)
        print(f"Saved rho1_slices.png")

    # --- Figure 6: Empirical vs Mean-Field critical boundary ---
    fig, ax = plt.subplots(figsize=(8, 6))

    # Empirical: peak χ per ρ
    emp_rhos = []
    emp_lams = []
    for i, rho in enumerate(rhos):
        j_peak = np.argmax(chi_grid[i, :])
        emp_rhos.append(rho)
        emp_lams.append(lambdas[j_peak])

    ax.plot(emp_lams, emp_rhos, 'ro-', linewidth=2, markersize=8, label='Empirical (peak χ)')

    # Mean-field
    if mf_rhos and mf_lams:
        sorted_pairs = sorted(zip(mf_lams, mf_rhos), key=lambda x: x[1])
        ax.plot([p[0] for p in sorted_pairs], [p[1] for p in sorted_pairs],
                'c--s', linewidth=2, markersize=8, label='Mean-field prediction')

    ax.set_xlabel('Critical λ*')
    ax.set_ylabel('Overcompleteness ρ = K/D')
    ax.set_title('Critical Boundary: Empirical vs Mean-Field')
    ax.legend()
    ax.set_xscale('log')
    ax.set_yscale('log')
    plt.tight_layout()
    fig.savefig(out / 'critical_boundary.png', dpi=150)
    plt.close(fig)
    print(f"Saved critical_boundary.png")

    print(f"\nAll figures saved to {out}/")


if __name__ == "__main__":
    plot_phase_diagrams()
