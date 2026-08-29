"""
scenario_generator.py
=====================
Latent-weather scenario generator for the stochastic HS-SS-MIRP.

Implements the generative mechanism of the CLAIO 2026 / LNOR short paper:
    Omega_s ~ Beta(alpha, beta)              (latent weather severity)
    tau_s   = 1 + kT * Omega_s               (affine transit-time multiplier)
    theta_s = 1 + kE * Omega_s ** gamma      (convex energy multiplier)
    demand:  R_is = R_i * (1 + eps_is),  eps lognormal, CV given, independent of Omega

Author: Dagoberto Cifuentes-Lobos (with drafting assistance)
Requires: numpy, scipy
"""

from dataclasses import dataclass, field
import numpy as np
from scipy import stats
from scipy.integrate import quad


@dataclass
class GeneratorConfig:
    """Calibration parameters of the latent-weather generator."""
    alpha: float = 2.0     # Beta shape (successes-like)
    beta: float = 5.0      # Beta shape (failures-like)
    kT: float = 0.4        # max transit-time inflation (affine slope)
    kE: float = 1.0        # max energy inflation (convex amplitude)
    gamma: float = 1.8     # convexity exponent (>1)
    demand_cv: float = 0.12  # coefficient of variation of demand multiplier
    seed: int = 2026       # RNG seed for reproducibility


@dataclass
class ScenarioSet:
    """Container for one generated scenario set."""
    Omega: np.ndarray            # (S,) latent severities
    tau: np.ndarray              # (S,) transit-time multipliers
    theta: np.ndarray            # (S,) energy multipliers
    demand_mult: np.ndarray      # (S, n_ports) demand multipliers 1+eps
    config: GeneratorConfig = field(repr=False, default=None)


def lognormal_params(cv: float):
    """Return (mu, sigma) of a lognormal with mean 1 and given CV."""
    sigma = np.sqrt(np.log(1.0 + cv ** 2))
    mu = -0.5 * sigma ** 2
    return mu, sigma


def generate(S: int, n_ports: int, cfg: GeneratorConfig) -> ScenarioSet:
    """Draw a scenario set of size S for a network with n_ports demand ports."""
    rng = np.random.default_rng(cfg.seed)
    Omega = rng.beta(cfg.alpha, cfg.beta, S)
    tau = 1.0 + cfg.kT * Omega
    theta = 1.0 + cfg.kE * Omega ** cfg.gamma
    mu, sigma = lognormal_params(cfg.demand_cv)
    demand_mult = rng.lognormal(mu, sigma, size=(S, n_ports))
    return ScenarioSet(Omega=Omega, tau=tau, theta=theta,
                       demand_mult=demand_mult, config=cfg)


def closed_form_expectations(cfg: GeneratorConfig):
    """Return (E[tau], E[theta]) by exact integration of the Beta density."""
    E_Omega = cfg.alpha / (cfg.alpha + cfg.beta)
    pdf = stats.beta(cfg.alpha, cfg.beta).pdf
    E_Omega_gamma, _ = quad(lambda x: (x ** cfg.gamma) * pdf(x), 0.0, 1.0)
    return 1.0 + cfg.kT * E_Omega, 1.0 + cfg.kE * E_Omega_gamma


def tail_probabilities(cfg: GeneratorConfig, N: int = 10_000, seed: int = None):
    """Empirical tail probabilities of tau and theta from a large reference sample."""
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    Om = rng.beta(cfg.alpha, cfg.beta, N)
    tau = 1.0 + cfg.kT * Om
    theta = 1.0 + cfg.kE * Om ** cfg.gamma
    return {
        "P(theta>1.25)": float((theta > 1.25).mean()),
        "P(theta>1.40)": float((theta > 1.40).mean()),
        "P(tau>1.15)":  float((tau > 1.15).mean()),
        "skew_Omega":   float(stats.skew(Om)),
        "skew_theta":   float(stats.skew(theta)),
        "median_theta": float(np.median(theta)),
        "mean_theta":   float(theta.mean()),
    }


if __name__ == "__main__":
    cfg = GeneratorConfig()
    ss = generate(S=30, n_ports=1, cfg=cfg)
    Et, Eth = closed_form_expectations(cfg)
    print(f"E[tau]  (closed form) = {Et:.4f}   sample mean = {ss.tau.mean():.4f}")
    print(f"E[theta](closed form) = {Eth:.4f}   sample mean = {ss.theta.mean():.4f}")
    print(f"corr(tau, theta) = {np.corrcoef(ss.tau, ss.theta)[0,1]:.4f}")
