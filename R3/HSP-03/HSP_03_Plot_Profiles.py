#!/usr/bin/env python3
"""Reproduce the intrinsic Hellinger entropy-profile figure and data.

Requires NumPy, SciPy, and Matplotlib.  Run this file directly; all output
is written beside the script, or to the directory specified by --output.
The numerical quadrature is used only for illustration.  The exact
definition and rational certificate of the optimal exponent are separate.

The stable formulas used here are

  H(sqrt(1-h^2)) = H(1) - 2 sqrt(h) 2F1(1/4,1/2;5/4;h^2),
  log(E_*(h)/(1-h)) = integral_0^h eta_crit(t)/(1+t) dt.

The second identity removes the logarithmic singularity at h=1.
Integrating with t=x^2 also removes the square-root behavior at h=0.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import gamma, hyp2f1


H_ONE = math.sqrt(math.pi) * gamma(0.25) / (2.0 * gamma(0.75))
CERTIFIED_H_INTERVAL = (
    "0.05471049905042551754",
    "0.05471049905042551755",
)
CERTIFIED_ETA_INTERVAL = (
    "0.66115674259126717",
    "0.66115674259126718",
)


def intrinsic_h(h: float) -> float:
    """Return H(sqrt(1-h^2)), using the stable endpoint formula."""
    if not 0.0 <= h <= 1.0:
        raise ValueError("height must lie in [0,1]")
    if h <= 0.5:
        return H_ONE - 2.0 * math.sqrt(h) * hyp2f1(
            0.25, 0.5, 1.25, h * h
        )
    r = (1.0 - h) * (1.0 + h)
    return math.sqrt(r) * hyp2f1(0.5, 0.75, 1.5, r)


def eta_critical(h: float) -> float:
    """Evaluate the exact critical-exponent expression stably."""
    if h == 0.0:
        return 1.0 - 2.0 / H_ONE**2
    if h == 1.0:
        return 1.0
    r = (1.0 - h) * (1.0 + h)
    if r < 1.0e-3:
        # g(r) = [1-(H(sqrt(r))/sqrt(r))^(-2)]/r.
        # Terms through r^6 avoid cancellation as h approaches one.
        g = 0.5 + r * (
            3.0 / 40.0
            + r * (
                3.0 / 80.0
                + r * (
                    227.0 / 9600.0
                    + r * (
                        107.0 / 6400.0
                        + r * (21071.0 / 1664000.0 + r * 20053.0 / 1996800.0)
                    )
                )
            )
        )
        return -1.0 + 2.0 * (1.0 + h) * g
    value = intrinsic_h(h)
    return (1.0 + h - 2.0 * r / value**2) / (1.0 - h)


def stationary_equation(h: float) -> float:
    r = (1.0 - h) * (1.0 + h)
    y = math.sqrt(h) * intrinsic_h(h) / math.sqrt(r)
    return (1.0 + h) * y**3 - h * (1.0 - h) * y - 2.0 * h


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    h_star = brentq(stationary_equation, 0.04, 0.07, xtol=1.0e-15)
    eta_star = eta_critical(h_star)

    def ratio_integrand(x: float) -> float:
        return 2.0 * x * (eta_critical(x * x) - eta_star) / (1.0 + x * x)

    integral = solve_ivp(
        lambda x, _: [ratio_integrand(x)],
        (0.0, 1.0),
        [0.0],
        rtol=2.0e-12,
        atol=2.0e-14,
        dense_output=True,
        max_step=0.02,
    )
    if not integral.success:
        raise RuntimeError(integral.message)
    independent_endpoint, _ = quad(
        ratio_integrand, 0.0, 1.0, epsabs=1.0e-13, epsrel=1.0e-13
    )
    if abs(float(integral.y[0, -1]) - independent_endpoint) > 1.0e-10:
        raise RuntimeError("independent endpoint quadratures disagree")

    # The squared mesh resolves the steep initial part of eta_critical.
    h = np.unique(np.r_[np.linspace(0.0, 1.0, 1601) ** 2, h_star])
    eta = np.array([eta_critical(float(t)) for t in h])
    ratio = np.exp(integral.sol(np.sqrt(h))[0])
    power = (1.0 - h) * (1.0 + h) ** eta_star
    intrinsic = ratio * power
    endpoint_ratio = math.exp(independent_endpoint)

    with (args.output / "HSP_03_Intrinsic_Profile_Data.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["height", "eta_critical", "entropy_intrinsic", "entropy_power", "profile_ratio"]
        )
        writer.writerows(zip(h, eta, intrinsic, power, ratio))

    summary = {
        "minimizing_height_numerical": h_star,
        "optimal_exponent_numerical": eta_star,
        "minimizing_height_certified_interval": CERTIFIED_H_INTERVAL,
        "optimal_exponent_certified_interval": CERTIFIED_ETA_INTERVAL,
        "endpoint_profile_ratio_numerical": endpoint_ratio,
        "profile_ratio_endpoint_is_continuous_limit": True,
    }
    (args.output / "HSP_03_Intrinsic_Profile_Numerics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    blue = "#154b72"
    ochre = "#9b6621"
    purple = "#68447f"
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.75), layout="constrained")

    ax = axes[0]
    ax.plot(h, eta, color=blue, linewidth=1.6)
    ax.axhline(eta_star, color=ochre, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.plot(h_star, eta_star, "o", color=blue, markersize=3.4, zorder=4)
    ax.annotate(
        r"$h_*=0.05471049905\ldots$" + "\n" + r"$\eta_*=0.66115674259\ldots$",
        xy=(h_star, eta_star),
        xytext=(0.12, 0.85),
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": blue, "linewidth": 0.6},
        linespacing=1.6,
    )
    ax.set(xlim=(0.0, 1.0), ylim=(0.645, 1.012), xlabel="Height $h$", ylabel="$e(h)$")
    ax.set_title("(a)  Optimal power exponent", loc="left", pad=8)
    ax.set_xticks(np.linspace(0.0, 1.0, 6))
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", color="#dddddd", linewidth=0.45, zorder=0)

    ax = axes[1]
    ax.plot(h, ratio, color=purple, linewidth=1.6)
    ax.plot(1.0, endpoint_ratio, "o", color=purple, markersize=3.3, clip_on=False)
    ax.annotate(
        fr"$\approx {endpoint_ratio:.6f}$",
        xy=(1.0, endpoint_ratio),
        xytext=(0.48, 1.083),
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": purple, "linewidth": 0.6},
    )
    ax.set(
        xlim=(0.0, 1.0),
        ylim=(0.997, 1.101),
        xlabel="Height $h$",
        ylabel=r"$\mathcal{E}_*(h)/\mathcal{E}_{\eta_*}(h)$",
    )
    ax.set_title("(b)  Gain from the intrinsic profile", loc="left", pad=8)
    ax.set_xticks(np.linspace(0.0, 1.0, 6))
    ax.set_yticks([1.00, 1.03, 1.06, 1.09])
    ax.grid(axis="y", color="#dddddd", linewidth=0.45, zorder=0)

    fig.savefig(
        args.output / "HSP_03_Intrinsic_Profiles.pdf",
        metadata={"Title": "Intrinsic entropy profile and optimal power exponent", "Author": ""},
    )
    fig.savefig(args.output / "HSP_03_Intrinsic_Profiles.png", dpi=220)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
