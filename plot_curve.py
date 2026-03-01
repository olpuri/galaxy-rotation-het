#!/usr/bin/env python3
"""Plot rotation curve from CSV (./galaxy_sim ... out.csv) or compute from formulas."""

import sys
import numpy as np
import matplotlib.pyplot as plt

# Same formulas as C code
G = 4.30091e-6
FOUR_THIRDS_PI = 4.1887902047863905

def compute_curve(r, R, M_vis, rho0):
    m_vis = np.where(r >= R, M_vis, np.where(r > 0, M_vis * (r / R) ** 3, 0))
    m_halo = np.where(r > 0, FOUR_THIRDS_PI * rho0 * r ** 3, 0)
    m_tot = m_vis + m_halo
    v2 = np.where((r > 0) & (m_tot > 0), G * m_tot / r, 0)
    return np.sqrt(v2)

def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else "rotation_curve.csv"
    r, v = [], []
    try:
        with open(csv) as f:
            next(f)  # skip header
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 2:
                    r.append(float(parts[0]))
                    v.append(float(parts[1]))
    except FileNotFoundError:
        # Fallback: compute from formulas (same as C, works without GPU)
        R, M_vis, rho0 = 30.0, 5e10, 0.015
        r = np.linspace(R / 200000, R, 200000)
        v = compute_curve(r, R, M_vis, rho0)

    plt.figure(figsize=(8, 5))
    plt.plot(r, v, "b-", linewidth=0.8)
    plt.xlabel("Radius r (kpc)")
    plt.ylabel("Circular velocity v(r) [km/s]")
    plt.title("Galaxy Rotation Curve (visible + halo)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
