from __future__ import annotations
import sys, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from run_negative_mechanisms import CFG, RESULTS, FIGURES, build_raw_geometry, spectral_objective, surrogate_novelty, plot_save
from lgko.graphs import build_graph_instance

rows=[]
quantiles=(0.03,0.10,0.20,0.35,0.55,0.75,0.92)
for family in CFG.families:
    for seed in range(CFG.alignment_seeds):
        graph=build_graph_instance(family,5000+seed)
        Ls,Ks,_,_=build_raw_geometry(graph,graph.true_weights,CFG.beta)
        _,Kn,_,_=build_raw_geometry(graph,np.ones_like(graph.true_weights),CFG.beta)
        rng=np.random.default_rng(12000+seed)
        for q in quantiles:
            f,centroid,norm2=spectral_objective(Ls,q,5000+seed+int(100*q))
            for nlabels in (5,10,20):
                evaluated=np.sort(rng.choice(graph.n_nodes,size=nlabels,replace=False))
                test=np.setdiff1d(np.arange(graph.n_nodes),evaluated)
                for method,K in [('oracle',Ks),('naive',Kn)]:
                    pred,_=surrogate_novelty(K,evaluated,f[evaluated],CFG.ridge)
                    rmse=float(np.sqrt(np.mean((pred[test]-f[test])**2)))
                    maxerr=float(np.max(np.abs(pred[test]-f[test])))
                    rec=int(np.argmin(pred))
                    regret=float(f[rec]-f.min())
                    rows.append({'family':family,'seed':seed,'quantile':q,'spectral_centroid':centroid,
                                 'rkhs_norm':math.sqrt(norm2),'nlabels':nlabels,'method':method,
                                 'rmse':rmse,'max_error':maxerr,'recommendation_regret':regret})

df=pd.DataFrame(rows); df.to_csv(RESULTS/'spectral_fixed_design_raw.csv',index=False)
summary=df.groupby(['nlabels','method','quantile'],as_index=False).agg(rmse_median=('rmse','median'),max_error_median=('max_error','median'),recommendation_regret_median=('recommendation_regret','median'),rkhs_norm_median=('rkhs_norm','median'),centroid_median=('spectral_centroid','median'))
summary.to_csv(RESULTS/'spectral_fixed_design_summary.csv',index=False)

from scipy.stats import spearmanr
corr=[]
for method in ('oracle','naive'):
    for nlabels in (5,10,20):
        sub=df[(df.method==method)&(df.nlabels==nlabels)]
        for metric in ('rmse','max_error','recommendation_regret'):
            r=spearmanr(sub['rkhs_norm'],sub[metric])
            corr.append({'method':method,'nlabels':nlabels,'metric':metric,'spearman':float(r.statistic),'pvalue':float(r.pvalue)})
pd.DataFrame(corr).to_csv(RESULTS/'spectral_fixed_design_correlations.csv',index=False)

sub=summary[(summary.method=='oracle')&(summary.nlabels==10)]
plt.figure(figsize=(6.7,4.5))
plt.plot(sub['rkhs_norm_median'],sub['max_error_median'],marker='o',label='Maximum interpolation error')
plt.plot(sub['rkhs_norm_median'],sub['recommendation_regret_median'],marker='s',label='Recommendation regret')
plt.xlabel(r'Median oracle RKHS norm $\|f\|_{\mathcal{H}_{K_\star}}$')
plt.ylabel('Median error')
plt.title('Task alignment controls approximation, not kernel fidelity alone')
plt.legend()
plot_save(FIGURES/'spectral_rkhs_diagnostics.pdf')
print(summary.to_string(index=False))
