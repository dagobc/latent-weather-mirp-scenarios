"""
run_experiments.py
==================
Reproduces every number reported in the CLAIO 2026 / LNOR short paper:
  Table 1 : six representative scenario realizations (S = 30, seed 2026)
  Table 2 : summary statistics of the 30-scenario set
  Table 3 : sensitivity of the extreme-scenario profile to (beta, gamma)
  In-text : closed-form expectations, correlation, skewness, tail probabilities

Run:  python run_experiments.py
Requires: numpy, scipy (pip install numpy scipy)
"""

import numpy as np
from scenario_generator import (GeneratorConfig, generate,
                                closed_form_expectations, tail_probabilities)

LINE = "-" * 72


def table_1_and_2():
    cfg = GeneratorConfig()          # baseline: Beta(2,5), kT=0.4, kE=1.0, gamma=1.8
    ss = generate(S=30, n_ports=1, cfg=cfg)

    print(LINE)
    print("TABLE 1 - Representative scenarios (sorted by severity)")
    print(LINE)
    idx = np.argsort(ss.Omega)
    sel = idx[[0, 7, 14, 21, 27, 29]]     # spread across the sorted range
    print(f"{'#':>2} {'Omega':>7} {'tau':>7} {'theta':>7} {'1+eps':>7}")
    for k, s in enumerate(sel, 1):
        print(f"{k:>2} {ss.Omega[s]:>7.3f} {ss.tau[s]:>7.3f} "
              f"{ss.theta[s]:>7.3f} {ss.demand_mult[s,0]:>7.3f}")

    print()
    print(LINE)
    print("TABLE 2 - Summary of the 30-scenario set")
    print(LINE)
    for name, x in [("Omega", ss.Omega), ("tau", ss.tau), ("theta", ss.theta)]:
        print(f"{name:>6}: mean={x.mean():.3f} std={x.std():.3f} "
              f"min={x.min():.3f} max={x.max():.3f} p90={np.percentile(x,90):.3f}")

    Et, Eth = closed_form_expectations(cfg)
    print(f"\nClosed-form: E[tau]={Et:.4f}  E[theta]={Eth:.4f}")
    print(f"Sample corr(tau,theta) = {np.corrcoef(ss.tau, ss.theta)[0,1]:.3f}")

    print("\nReference-sample (N=10,000) tail/shape diagnostics:")
    for k, v in tail_probabilities(cfg).items():
        print(f"  {k:>14} = {v:.4f}")


def table_3_sensitivity():
    """Extreme-vs-regular profile under alternative (beta, gamma) calibrations."""
    print()
    print(LINE)
    print("TABLE 3 - Sensitivity of the severity profile (N = 10,000 per cell)")
    print(LINE)
    rows = [
        ("baseline",        dict(beta=5.0, gamma=1.8)),
        ("heavier tail",    dict(beta=3.0, gamma=1.8)),
        ("sharper convex",  dict(beta=5.0, gamma=2.5)),
        ("both",            dict(beta=3.0, gamma=2.5)),
    ]
    hdr = (f"{'calibration':<15} {'E[theta]':>9} {'P(th>1.25)':>11} "
           f"{'P(th>1.40)':>11} {'skew(th)':>9}")
    print(hdr)
    for label, kw in rows:
        cfg = GeneratorConfig(**kw)
        _, Eth = closed_form_expectations(cfg)
        t = tail_probabilities(cfg)
        print(f"{label:<15} {Eth:>9.4f} {t['P(theta>1.25)']:>11.4f} "
              f"{t['P(theta>1.40)']:>11.4f} {t['skew_theta']:>9.3f}")


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    table_1_and_2()
    table_3_sensitivity()
