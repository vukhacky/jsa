from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from run_negative_mechanisms import CFG, RESULTS, FIGURES, build_raw_geometry, surrogate_novelty, run_policy, plot_save
from lgko.graphs import build_graph_instance, learn_edge_weights

rows=[]; srows=[]
methods=('oracle','learned_80','naive','wrong')
for family in CFG.families:
    for seed in range(20):
        graph=build_graph_instance(family,6000+seed)
        Ls,Ks,_,_=build_raw_geometry(graph,graph.true_weights,CFG.beta)
        _,Kn,_,_=build_raw_geometry(graph,np.ones_like(graph.true_weights),CFG.beta)
        _,Kw,_,_=build_raw_geometry(graph,graph.wrong_weights,CFG.beta)
        rng=np.random.default_rng(15000+seed)
        order=rng.permutation(len(graph.edges)); count=max(graph.edge_features.shape[1]+2,int(np.ceil(.8*len(order))))
        weights=learn_edge_weights(graph,order[:count],CFG.observation_noise,CFG.edge_ridge,16000+seed)
        _,Kl,_,_=build_raw_geometry(graph,weights,CFG.beta)
        kmap={'oracle':Ks,'learned_80':Kl,'naive':Kn,'wrong':Kw}
        vals,vecs=np.linalg.eigh(Ks+1e-10*np.eye(graph.n_nodes))
        f=vecs@(np.sqrt(np.maximum(vals,0))*rng.normal(size=graph.n_nodes))
        f=(f-f.mean())/max(f.std(),1e-12)
        initial=np.sort(rng.choice(graph.n_nodes,size=CFG.initial_count,replace=False))
        eval10=np.sort(rng.choice(graph.n_nodes,size=10,replace=False)); test=np.setdiff1d(np.arange(graph.n_nodes),eval10)
        for method,K in kmap.items():
            pred,_=surrogate_novelty(K,eval10,f[eval10],CFG.ridge)
            rmse=float(np.sqrt(np.mean((pred[test]-f[test])**2)))
            srows.append({'family':family,'seed':seed,'method':method,'rmse':rmse})
            _,_,auc,final=run_policy(K,f,initial,CFG.budget,CFG.depth)
            rows.append({'family':family,'seed':seed,'method':method,'auc_regret':auc,'final_regret':final})

df=pd.DataFrame(rows); sdf=pd.DataFrame(srows)
df.to_csv(RESULTS/'oracle_gp_raw_optimization.csv',index=False); sdf.to_csv(RESULTS/'oracle_gp_raw_surrogate.csv',index=False)
summary=df.groupby('method',as_index=False).agg(auc_median=('auc_regret','median'),auc_mean=('auc_regret','mean'),final_median=('final_regret','median'))
ssum=sdf.groupby('method',as_index=False).agg(rmse_median=('rmse','median'),rmse_mean=('rmse','mean'))
summary.to_csv(RESULTS/'oracle_gp_raw_optimization_summary.csv',index=False); ssum.to_csv(RESULTS/'oracle_gp_raw_surrogate_summary.csv',index=False)
merged=summary.merge(ssum,on='method')
methods_order=['oracle','learned_80','naive','wrong']; x=np.arange(len(methods_order)); width=.36
plt.figure(figsize=(7.0,4.5))
rm=[float(merged[merged.method==m].rmse_median.iloc[0]) for m in methods_order]
au=[float(merged[merged.method==m].auc_median.iloc[0]) for m in methods_order]
rmn=np.asarray(rm)/min(rm); aun=np.asarray(au)/min(au)
plt.bar(x-width/2,rmn,width=width,label='Relative surrogate RMSE')
plt.bar(x+width/2,aun,width=width,label='Relative AUC regret')
plt.xticks(x,methods_order)
plt.ylabel('Ratio to the best method')
plt.title('A task-aligned oracle kernel gives a modest positive control')
plt.legend()
plot_save(FIGURES/'oracle_gp_prediction_vs_optimization.pdf')
print(merged.to_string(index=False))
