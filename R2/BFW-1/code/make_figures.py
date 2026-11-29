"""Reproduce analytic figures. These plots contain no estimated conic dimensions."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
# Embed TrueType outlines rather than Type 3 fonts in the PDF figure.
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)

rho = np.linspace(0, 1, 1001)
critical = 2**(-.5)
kappa = np.where(rho <= critical, 2*rho**2, 4*rho**2*(1-rho**2))
fig, ax = plt.subplots(figsize=(6.3, 3.1))
ax.plot(rho, kappa, linewidth=1.8, label=r'$\kappa(\rho)$')
ax.axvline(critical, linestyle='--', linewidth=1.0, label=r'$\rho_c=1/\sqrt{2}$')
ax.set(xlabel=r'Correlation $\rho$', ylabel=r'Limiting coefficient $\kappa(\rho)$',
       xlim=(0,1), ylim=(0,1.08))
ax.legend(frameon=False, loc='upper left')
ax.grid(True, alpha=.22)
fig.tight_layout(pad=.6)
fig.savefig(OUT/'conic_profile.pdf', bbox_inches='tight')
plt.close(fig)
print('Wrote figures/conic_profile.pdf (analytic limiting curve).')
