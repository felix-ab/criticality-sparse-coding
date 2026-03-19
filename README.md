# Criticality in Sparse Coding

Mapping phase transitions in a binary sparse coding model via Gibbs sampling.

This project investigates whether neural population codes operate near a critical point, and what drives that criticality. We sweep two parameters — sparsity prior (λ) and overcompleteness (ρ = K/D) — and measure classic signatures of criticality: susceptibility, autocorrelation time, and lag-1 autocorrelation. We also test a mean-field stability predictor and probe bistable inference under ambiguous stimuli.

The model is the binary sparse coding sampler from [Haefner et al. (NeurIPS 2018)](https://proceedings.neurips.cc/paper_files/paper/2018/hash/8416b002de44f2d6a87df0afc29e5f9b-Abstract.html), implemented from scratch and validated against the original MATLAB code.

---

## Results

### Phase Diagram

Sweeping 12 values of λ × 5 values of ρ × 10 seeds (600 runs total):

- All three criticality metrics (χ, τ, ρ₁) peak at the same boundary — consistent with a genuine phase transition
- The critical boundary shifts left (to lower λ) as overcompleteness ρ increases
- For ρ ≤ 2.0, the critical point falls outside the biologically sparse regime (λ < 0.05); sparsity and criticality coexist only for ρ > 2.0

**Key numbers (ρ = 4.0, peak at λ = 0.40):**
- Susceptibility χ = 0.208
- Integrated autocorrelation time τ = 6.24
- Lag-1 autocorrelation ρ₁ = 0.797
- Shuffle control: ρ₁ collapses to ~0 (confirms genuine temporal dynamics)

### Mean-Field Predictor

The mean-field critical boundary is:

```
λ*(1 - λ*) · λ_max(W^T W) / σ² = 1
```

This predicts the empirical χ peak qualitatively but overestimates by ~100x. The gap is a finding: negative off-diagonal couplings in W^T W create frustration (conflicting constraints), producing a qualitatively different regime from standard Ising models where mean-field is off by 2–5x.

### Bistability

Under ambiguous stimuli (average of two projective fields), the sampler alternates between two interpretations — analogous to perceptual bistability (Necker cube, binocular rivalry).

- Dwell time increases monotonically toward the critical boundary, consistent with critical slowing down
- Dwell time and susceptibility dissociate: susceptibility keeps growing past the dwell-time plateau (they measure different things — global fluctuations vs. commitment)
- Mode occupancy shifts from "ambiguous" at low λ to balanced mode1/mode2 near the χ peak

### Key Insight

**Cortical overcompleteness (K > D) may be required for both sparsity and criticality to coexist.** For undercomplete or barely-complete dictionaries, the critical point requires most neurons to be active — not sparse. Biological cortex has ~10x more neurons than inputs to V1, which this analysis suggests is not coincidental.

---

## Structure

```
src/
  gibbs_sampler.py        Binary sparse coding Gibbs sampler + Gabor dictionary
  metrics.py              Susceptibility, autocorrelation time, ρ₁, mean-field predictor
  experiment.py           Full (λ, ρ) sweep orchestration
  bistability.py          Bistable inference under ambiguous stimuli
  visualize.py            Phase diagram heatmaps
  visualize_bistability.py  Bistability analysis plots

results/
  figures/                10 publication-ready figures
  sweep_results.json      Raw sweep data (600 runs)
  bistability_results.json  Bistability run data
  mean_field_predictions.json  λ* per ρ from mean-field formula
```

---

## Setup

```bash
git clone https://github.com/felix-ab/criticality-sparse-coding
cd criticality-sparse-coding
python -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib
```

Python 3.10+ required. No GPU needed — all runs complete in under 60s on a laptop.

---

## Running

**Full sweep (600 runs, ~54s on M4 Pro):**
```bash
python src/experiment.py
```
Writes `results/sweep_results.json` and `results/mean_field_predictions.json`.

**Bistability analysis (600 runs, ~2 min):**
```bash
python src/bistability.py
```
Writes `results/bistability_results.json`.

**Generate figures:**
```bash
python src/visualize.py
python src/visualize_bistability.py
```
Writes all figures to `results/figures/`.

**Run everything:**
```bash
python src/experiment.py && python src/bistability.py && python src/visualize.py && python src/visualize_bistability.py
```

---

## Figures

| Figure | Description |
|--------|-------------|
| `susceptibility_heatmap.png` | χ across (λ, ρ) — primary phase diagram |
| `autocorrelation_time_heatmap.png` | τ across (λ, ρ) |
| `lag1_autocorrelation_heatmap.png` | ρ₁ across (λ, ρ) |
| `critical_boundary.png` | Empirical χ peak vs. mean-field λ* prediction |
| `rho1_slices.png` | ρ₁ vs λ per ρ value, with shuffle control |
| `shuffle_control.png` | Shuffle control validation |
| `dwell_time_heatmap.png` | Mean dwell time under ambiguous stimuli |
| `bistability_slices.png` | Dwell time vs λ per ρ |
| `dwell_vs_susceptibility.png` | Dwell / χ dissociation |
| `mode_occupancy.png` | Mode1 / mode2 / ambiguous fractions |

---

## References

- Haefner, R.M., Berkes, P., & Fiser, J. (2016). Perceptual decision-making as probabilistic inference by neural sampling. *Neuron*, 90(3), 649–660.
- Haefner, R.M. et al. (2018). A sampling-based framework for uncertainty in neural population codes. *NeurIPS 2018*.
- Baker, C. et al. (2024). Critical dynamics in cortical population codes. *PNAS*.
- Tkacik, G. et al. (2015). Thermodynamics and signatures of criticality in a network of neurons. *PNAS*, 112(37), 11508–11513.
- Beggs, J.M. & Plenz, D. (2003). Neuronal avalanches in neocortical circuits. *Journal of Neuroscience*, 23(35), 11167–11177.
