from __future__ import annotations
import sys, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from run_negative_mechanisms import CFG, RESULTS, FIGURES, build_raw_geometry, run_policy, plot_save
from lgko.graphs import build_graph_instance, learn_edge_weights
from lgko.geometry import relative_spectral_error, relative_frobenius_error
from lgko.objectives import generate_objective, local_initial_design

fractions=(0.05,0.10,0.20,0.40,0.80)
rows=[]
for family in CFG.families:
    for seed in range(10):
        graph=build_graph_instance(family,7000+seed)
        Ls,Ks,_,_=build_raw_geometry(graph,graph.true_weights,CFG.beta)
        Ln,Kn,_,_=build_raw_geometry(graph,np.ones_like(graph.true_weights),CFG.beta)
        Lw,Kw,_,_=build_raw_geometry(graph,graph.wrong_weights,CFG.beta)
        kmap={'oracle':(Ls,Ks),'naive':(Ln,Kn),'wrong':(Lw,Kw)}
        rng=np.random.default_rng(18000+seed); order=rng.permutation(len(graph.edges))
        for frac in fractions:
            count=max(graph.edge_features.shape[1]+2,int(math.ceil(frac*len(order))))
            weights=learn_edge_weights(graph,order[:count],CFG.observation_noise,CFG.edge_ridge,19000+seed)
            L,K,_,_=build_raw_geometry(graph,weights,CFG.beta)
            kmap[f'learned_{int(100*frac):02d}']=(L,K)
        for kind in ('aligned','moderate','misaligned'):
            obj=generate_objective(graph,Ls,kind,7000+seed)
            initial=local_initial_design(obj,CFG.initial_count)
            for method,(L,K) in kmap.items():
                _,_,auc,final=run_policy(K,obj.values,initial,CFG.budget,CFG.depth)
                rows.append({'family':family,'seed':seed,'objective':kind,'method':method,'auc_regret':auc,'final_regret':final,
                             'operator_error':relative_spectral_error(L,Ls),'kernel_error':relative_frobenius_error(K,Ks)})

df=pd.DataFrame(rows); df.to_csv(RESULTS/'geometry_regret_raw.csv',index=False)
summary=df.groupby(['objective','method'],as_index=False).agg(auc_median=('auc_regret','median'),auc_mean=('auc_regret','mean'),final_median=('final_regret','median'),operator_error_median=('operator_error','median'),kernel_error_median=('kernel_error','median'))
summary.to_csv(RESULTS/'geometry_regret_summary.csv',index=False)
corr=[]; learned=df[df.method.str.startswith('learned_')]
for (family,seed,objective),g in learned.groupby(['family','seed','objective']):
    r=spearmanr(g.operator_error,g.auc_regret)
    corr.append({'family':family,'seed':seed,'objective':objective,'spearman':float(r.statistic) if np.isfinite(r.statistic) else np.nan})
pd.DataFrame(corr).to_csv(RESULTS/'geometry_regret_correlations.csv',index=False)
plt.figure(figsize=(6.7,4.5))
for objective,marker in [('aligned','o'),('moderate','s'),('misaligned','^')]:
    sub=learned[learned.objective==objective]
    plt.scatter(sub.operator_error,sub.auc_regret,alpha=.38,marker=marker,label=objective)
plt.xlabel('Relative operator error')
plt.ylabel('AUC regret')
plt.title('Closer structural geometry does not order optimization quality')
plt.legend()
plot_save(FIGURES/'geometry_error_vs_regret.pdf')
print(summary.to_string(index=False))
