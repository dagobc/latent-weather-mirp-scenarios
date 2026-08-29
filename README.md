# Latent-Weather Scenario Generator for Stochastic Maritime Inventory Routing

https://zenodo.org/badge/1350855336.svg

Companion code for:

> Cifuentes-Lobos, D., Pradenas, L., Parada, V. (2026). *A Latent-Weather Scenario Generation Methodology for Stochastic Maritime Inventory Routing with Hybrid-Electric Vessels.* CLAIO 2026, Lecture Notes in Operations Research, Springer.

## What this is

A five-parameter scenario generator for two-stage stochastic Maritime Inventory Routing Problems (MIRP) with hybrid-electric fleets. A single latent weather severity factor Ω ~ Beta(α, β) drives:

- an **affine transit-time multiplier**: τ = 1 + κ_T · Ω
- a **convex propulsion-energy multiplier**: θ = 1 + κ_E · Ω^γ (γ > 1)

while demand varies through independent lognormal multipliers. Because both multipliers are monotone in the same Ω, every scenario with worse travel times also has worse energy consumption (rank consistency by construction), and the Beta(2, 5) baseline yields right-skewed scenario sets with many moderate and few extreme realizations.

## Files

| File | Purpose |
|------|---------|
| `scenario_generator.py` | Importable module: `GeneratorConfig` (parameters + seed), `generate()`, closed-form expectations, tail diagnostics. |
| `run_experiments.py` | Reproduces every number in the paper (Tables 1–3 and all in-text values). |

## Requirements

Python ≥ 3.9 with:

```bash
pip install numpy scipy
```

## Reproducing the paper

```bash
python run_experiments.py
```

This prints Table 1 (six representative scenarios), Table 2 (summary statistics of the 30-scenario set), the closed-form checks (E[τ] = 1.1143, E[θ] = 1.1283), the correlation corr(τ, θ) = 0.983, the N = 10,000 tail diagnostics, and Table 3 (sensitivity over β and γ). All results are deterministic: the seed is fixed at 2026 via NumPy's `default_rng`.

## Using the generator in your own model

```python
from scenario_generator import GeneratorConfig, generate

cfg = GeneratorConfig()               # baseline: Beta(2,5), kT=0.4, kE=1.0, gamma=1.8
ss = generate(S=30, n_ports=6, cfg=cfg)

# ss.tau[s]            -> scale every travel time in scenario s
# ss.theta[s]          -> scale every arc propulsion energy in scenario s
# ss.demand_mult[s,i]  -> scale port i's nominal demand in scenario s
```

Calibration knobs (see Section 3.5 of the paper): lower `beta` for more frequent hard scenarios; raise `gamma` for rarer but sharper ones; set `kT`/`kE` from the maximum credible slowdown and energy increase; fit `(alpha, beta)` to a target mean and 90th percentile of normalized severity.

Note: the fixed seed reproduces the paper's illustration. For statistical studies (e.g., SAA convergence), use multiple seeds.

## License

MIT — see `LICENSE`.
