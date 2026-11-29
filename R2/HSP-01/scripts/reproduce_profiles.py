"""Reproduce the two panels in the manuscript and check their analytic ordering.

Run python reproduce_profiles.py --output results. Requires numpy, scipy,
and matplotlib. Plotted values are numerical illustrations.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import platform

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import scipy
from scipy import integrate, optimize, special, stats

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
out = parser.parse_args().output
out.mkdir(parents=True, exist_ok=True)
c0 = math.pi**2/4

def profile(u):
    """Return the mean level and minimum production for 1-m = exp(-u)."""
    if u < 1.e-6:
        return 0.5+u/16, c0*(1+u*u/32)
    q = math.exp(-u)
    m = -math.expm1(-u)
    k, e = special.ellipkm1(q), special.ellipe(m)
    return (k-e)/(m*k), k*e

def gamma(r):
    r = max(r, 1-r)
    def objective(u):
        theta, c = profile(u)
        return c+r/theta+(1-r)/(1-theta)
    fit = optimize.minimize_scalar(objective, bounds=(0.,30.), method="bounded",
                                   options={"xatol":1.e-11})
    return min(objective(0.),fit.fun)

theta = np.linspace(.1,.9,201)
elliptic = np.array([profile(optimize.brentq(
    lambda z: profile(z)[0]-max(t,1-t),0.,40.))[1]/c0 for t in theta])
elementary = 1/(4*theta*(1-theta))
r = np.linspace(0,1,201)
mixed = np.array([gamma(t) for t in r])
closed = (np.sqrt(r+c0/4)+np.sqrt(1-r+c0/4))**2
additive = c0+(np.sqrt(r)+np.sqrt(1-r))**2
assert np.all(elliptic+1e-10 >= elementary)
assert np.all(mixed+1e-10 >= closed) and np.all(closed+1e-10 >= additive)
assert abs(mixed[len(r)//2]-(c0+2)) < 1e-11
for filename, names, values in [
    ("gaussian.csv",["theta","normalized_exact","normalized_lower"],[theta,elliptic,elementary]),
    ("mixed.csv",["r","elliptic","closed_form","additive"],[r,mixed,closed,additive])]:
    with (out/filename).open("w",newline="") as fh:
        writer=csv.writer(fh); writer.writerow(names); writer.writerows(zip(*values))

plt.rcParams.update({"font.family":"DejaVu Serif","font.size":9,"pdf.fonttype":42})
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.2,2.75),layout="constrained")
ax.plot(theta,elliptic,color="#155475",label=r"$C(\theta)/(\pi^2/4)$")
ax.plot(theta,elementary,"--",color="#905623",label=r"$1/[4\theta(1-\theta)]$")
ax.set(xlabel=r"$\theta$",ylabel="Normalized production",title="(a) Gaussian production")
bx.plot(r,mixed,color="#155475",label=r"Elliptic bound $\Gamma$")
bx.plot(r,closed,"--",color="#905623",label="Closed-form bound")
bx.plot(r,additive,":",color="#2c6b4e",label="Additive bound")
bx.set(xlabel=r"$r=V_+$, $V_-=1-r$, $b=1$",ylabel="Production coefficient",
       title="(b) Mixed coefficients")
for panel in (ax,bx):
    panel.spines[["right","top"]].set_visible(False)
    panel.legend(frameon=False,fontsize=8)
fig.savefig(out/"HSP_01_Gaussian_Profiles.pdf",metadata={"CreationDate":None,"ModDate":None})
plt.close(fig)

# The two tails are evaluated independently to avoid subtracting a number close to one.
jg, err=integrate.quad(lambda x:2*math.sqrt(special.ndtr(x)*special.ndtr(-x)),
                      0,40,epsabs=1e-12)
checks={}
for n in (1,4,16,64,256,1024):
    ix=np.arange(n)
    vals=[]
    for p in (1e-5,.01,.25,.5,.95):
        jb=np.sqrt(stats.binom.sf(ix,n,p)*stats.binom.cdf(ix,n,p)).sum()
        vals.append(float(jb/math.sqrt(n*p*(1-p))))
    assert max(vals)<7
    checks[str(n)]=vals
(out/"numeric_checks.json").write_text(json.dumps({
    "standard_normal_J_squared":jg*jg,"quadrature_error_estimate_for_J":err,
    "binomial_J_over_sd_columns":[1e-5,.01,.25,.5,.95],
    "binomial_J_over_sd":checks,"python":platform.python_version(),
    "numpy":np.__version__,"scipy":scipy.__version__,"matplotlib":matplotlib.__version__
},indent=2)+"\n")
