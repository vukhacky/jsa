from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import linregress, spearmanr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from lgko.graphs import build_graph_instance, learn_edge_weights
from lgko.geometry import normalized_laplacian, relative_frobenius_error, relative_spectral_error
from lgko.objectives import generate_objective, local_initial_design


@dataclass(frozen=True)
class Config:
    families: tuple[str, ...] = ('grid', 'sbm', 'barbell', 'hypercube')
    beta: float = 2.0
    ridge: float = 1e-6
    rho: float = 1e-3
    initial_count: int = 5
    budget: int = 24
    depth: float = 0.30
    perturb_scales: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20)
    perturb_seeds: int = 5
    margin_seeds: int = 8
    hybrid_seeds: int = 10
    alignment_seeds: int = 8
    path_seeds: int = 6
    observation_noise: float = 0.08
    edge_ridge: float = 0.10


CFG = Config()
RESULTS = ROOT.parent / 'results'
FIGURES = ROOT.parent / 'figures'
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def heat_kernel_raw(laplacian: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vals, vecs = eigh(laplacian)
    kernel = (vecs * np.exp(-beta * vals)[None, :]) @ vecs.T
    kernel = 0.5 * (kernel + kernel.T)
    return kernel, vals, vecs


def build_raw_geometry(graph, weights: np.ndarray, beta: float):
    lap = normalized_laplacian(graph.n_nodes, graph.edges, weights)
    ker, vals, vecs = heat_kernel_raw(lap, beta)
    return lap, ker, vals, vecs


def surrogate_novelty(kernel: np.ndarray, evaluated: np.ndarray, y: np.ndarray, ridge: float):
    Kss = kernel[np.ix_(evaluated, evaluated)]
    A = Kss + ridge * np.eye(len(evaluated))
    coeff = np.linalg.solve(A, y)
    cross = kernel[:, evaluated]
    pred = cross @ coeff
    solved = np.linalg.solve(A, cross.T)
    nov = np.diag(kernel) - np.sum(cross * solved.T, axis=1)
    return pred, np.maximum(nov, 0.0)


def target_value(y: np.ndarray, depth: float, minimum_scale: float = 0.08) -> float:
    scale = max(float(np.std(y)), minimum_scale)
    return float(np.min(y) - depth * scale)


def acquisition(kernel: np.ndarray, objective: np.ndarray, evaluated: np.ndarray, depth: float):
    y = objective[evaluated]
    pred, nov = surrogate_novelty(kernel, evaluated, y, CFG.ridge)
    c = target_value(y, depth)
    score = (c - pred) ** 2 / (nov + CFG.rho)
    return pred, nov, score


def deterministic_argmin(values: np.ndarray, candidates: np.ndarray) -> int:
    local = values[candidates]
    minimum = np.min(local)
    ties = candidates[np.flatnonzero(np.isclose(local, minimum, rtol=1e-11, atol=1e-13))]
    return int(np.min(ties))


def run_policy(kernel: np.ndarray, objective: np.ndarray, initial: np.ndarray, budget: int, depth: float):
    selected = list(map(int, initial))
    while len(selected) < budget:
        evaluated = np.asarray(selected, dtype=int)
        mask = np.ones(objective.size, dtype=bool)
        mask[evaluated] = False
        candidates = np.flatnonzero(mask)
        _, _, score = acquisition(kernel, objective, evaluated, depth)
        selected.append(deterministic_argmin(score, candidates))
    sel = np.asarray(selected, dtype=int)
    optimum = float(objective.min())
    regrets = np.minimum.accumulate(objective[sel]) - optimum
    return sel, regrets, float(np.mean(regrets)), float(regrets[-1])


def run_hybrid_policy(mean_kernel: np.ndarray, novelty_kernel: np.ndarray, objective: np.ndarray,
                      initial: np.ndarray, budget: int, depth: float):
    selected = list(map(int, initial))
    while len(selected) < budget:
        evaluated = np.asarray(selected, dtype=int)
        mask = np.ones(objective.size, dtype=bool)
        mask[evaluated] = False
        candidates = np.flatnonzero(mask)
        y = objective[evaluated]
        pred, _ = surrogate_novelty(mean_kernel, evaluated, y, CFG.ridge)
        _, nov = surrogate_novelty(novelty_kernel, evaluated, y, CFG.ridge)
        c = target_value(y, depth)
        score = (c - pred) ** 2 / (nov + CFG.rho)
        selected.append(deterministic_argmin(score, candidates))
    sel = np.asarray(selected, dtype=int)
    optimum = float(objective.min())
    regrets = np.minimum.accumulate(objective[sel]) - optimum
    return sel, regrets, float(np.mean(regrets)), float(regrets[-1])


def learned_geometry(graph, fraction: float, seed: int):
    rng = np.random.default_rng(seed + 5000)
    order = rng.permutation(graph.edges.shape[0])
    count = max(graph.edge_features.shape[1] + 2, int(math.ceil(fraction * len(order))))
    count = min(count, len(order))
    weights = learn_edge_weights(graph, order[:count], CFG.observation_noise, CFG.edge_ridge, seed + 6000)
    return build_raw_geometry(graph, weights, CFG.beta)


def plot_save(path: Path):
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()


def experiment_perturbation():
    rows = []
    for family in CFG.families:
        for seed in range(CFG.perturb_seeds):
            graph = build_graph_instance(family, 100 + seed)
            Ls, Ks, _, _ = build_raw_geometry(graph, graph.true_weights, CFG.beta)
            obj = generate_objective(graph, Ls, 'aligned', 100 + seed)
            initial = local_initial_design(obj, 8)
            ps, vs, gs = acquisition(Ks, obj.values, initial, 0.5)
            mask = np.ones(graph.n_nodes, dtype=bool); mask[initial] = False
            rng = np.random.default_rng(10000 + seed)
            direction = rng.normal(size=graph.true_weights.size)
            direction -= direction.mean(); direction /= max(direction.std(), 1e-12)
            for scale in CFG.perturb_scales:
                w = graph.true_weights * np.exp(scale * direction); w /= w.mean()
                L, K, _, _ = build_raw_geometry(graph, w, CFG.beta)
                p, v, g = acquisition(K, obj.values, initial, 0.5)
                rows.append({
                    'family': family, 'seed': seed, 'scale': scale,
                    'operator_error': relative_spectral_error(L, Ls),
                    'kernel_error': relative_frobenius_error(K, Ks),
                    'prediction_error': float(np.max(np.abs(p[mask]-ps[mask])) / max(np.max(np.abs(ps[mask])), 0.1)),
                    'novelty_error': float(np.max(np.abs(v[mask]-vs[mask])) / max(np.max(np.abs(vs[mask])), 0.1)),
                    'acquisition_error': float(np.max(np.abs(g[mask]-gs[mask])) / max(np.max(np.abs(gs[mask])), 0.1)),
                })
    df = pd.DataFrame(rows); df.to_csv(RESULTS/'perturbation_raw.csv', index=False)
    slope_rows=[]
    for family, group in df.groupby('family'):
        med=group.groupby('scale',as_index=False).median(numeric_only=True)
        for response in ['kernel_error','prediction_error','novelty_error','acquisition_error']:
            res=linregress(np.log10(med['operator_error']), np.log10(med[response]))
            slope_rows.append({'family':family,'response':response,'slope':res.slope,'r_squared':res.rvalue**2})
    slopes=pd.DataFrame(slope_rows); slopes.to_csv(RESULTS/'perturbation_slopes.csv',index=False)
    med=df.groupby('scale',as_index=False).median(numeric_only=True)
    plt.figure(figsize=(6.6,4.5))
    for col,label in [('kernel_error','Kernel'),('novelty_error','Novelty'),('acquisition_error','Acquisition')]:
        plt.loglog(med['operator_error'],med[col],marker='o',label=label)
    x=med['operator_error'].to_numpy(); y0=med['kernel_error'].iloc[0]
    plt.loglog(x,y0*x/x[0],linestyle='--',label='Slope one')
    plt.xlabel('Relative operator error')
    plt.ylabel('Relative downstream error')
    plt.title('Stable propagation from geometry to acquisition')
    plt.legend()
    plot_save(FIGURES/'perturbation_scaling.pdf')
    return df, slopes


def experiment_margins():
    rows=[]
    methods=('learned_20','learned_80','naive','wrong')
    for family in CFG.families:
        for seed in range(CFG.margin_seeds):
            graph=build_graph_instance(family,1000+seed)
            Ls,Ks,_,_=build_raw_geometry(graph,graph.true_weights,CFG.beta)
            Ln,Kn,_,_=build_raw_geometry(graph,np.ones_like(graph.true_weights),CFG.beta)
            Lw,Kw,_,_=build_raw_geometry(graph,graph.wrong_weights,CFG.beta)
            L20,K20,_,_=learned_geometry(graph,0.20,1000+seed)
            L80,K80,_,_=learned_geometry(graph,0.80,1000+seed)
            kernel_map={'learned_20':K20,'learned_80':K80,'naive':Kn,'wrong':Kw}
            op_map={'learned_20':relative_spectral_error(L20,Ls),'learned_80':relative_spectral_error(L80,Ls),'naive':relative_spectral_error(Ln,Ls),'wrong':relative_spectral_error(Lw,Ls)}
            for kind in ('aligned','moderate','misaligned'):
                obj=generate_objective(graph,Ls,kind,1000+seed)
                history=list(map(int,local_initial_design(obj,CFG.initial_count)))
                while len(history)<CFG.budget:
                    evaluated=np.asarray(history,dtype=int)
                    mask=np.ones(graph.n_nodes,dtype=bool); mask[evaluated]=False
                    candidates=np.flatnonzero(mask)
                    _,_,gstar=acquisition(Ks,obj.values,evaluated,CFG.depth)
                    order=candidates[np.argsort(gstar[candidates],kind='mergesort')]
                    xstar=int(order[0])
                    margin=float(gstar[order[1]]-gstar[order[0]]) if len(order)>1 else float('inf')
                    for method in methods:
                        _,_,ghat=acquisition(kernel_map[method],obj.values,evaluated,CFG.depth)
                        xhat=deterministic_argmin(ghat,candidates)
                        eta=float(np.max(np.abs(ghat[candidates]-gstar[candidates])))
                        chi=float(2*eta/margin) if margin>1e-15 else float('inf')
                        rows.append({'family':family,'seed':seed,'objective':kind,'step':len(history)+1,'method':method,
                                     'operator_error':op_map[method],'margin':margin,'acquisition_error':eta,'chi':chi,'agree':int(xhat==xstar)})
                    history.append(xstar)
    df=pd.DataFrame(rows); df.to_csv(RESULTS/'margin_query_flips.csv',index=False)
    finite=df[np.isfinite(df['chi'])].copy()
    bins=[0,0.25,0.5,1,2,5,10,np.inf]
    labels=['[0,.25)','[.25,.5)','[.5,1)','[1,2)','[2,5)','[5,10)','[10,inf)']
    finite['chi_bin']=pd.cut(finite['chi'],bins=bins,labels=labels,right=False)
    summary=(finite.groupby('chi_bin',observed=False).agg(count=('agree','size'),disagreement_rate=('agree',lambda s:1-float(np.mean(s)))).reset_index())
    summary.to_csv(RESULTS/'margin_query_flip_summary.csv',index=False)
    violations=int(((finite['chi']<1)&(finite['agree']==0)).sum())
    pd.DataFrame([{'chi_lt_one_count':int((finite['chi']<1).sum()),'violations':violations,'total':len(finite)}]).to_csv(RESULTS/'margin_theorem_check.csv',index=False)
    plt.figure(figsize=(6.7,4.4))
    x=np.arange(len(summary))
    plt.plot(x,summary['disagreement_rate'],marker='o')
    plt.xticks(x,summary['chi_bin'],rotation=30,ha='right')
    plt.ylim(-0.03,1.03)
    plt.ylabel('Empirical query-disagreement rate')
    plt.xlabel(r'Margin-normalized error $\chi=2\|\widehat G-G_\star\|_\infty/\Delta$')
    plt.title('Query flips occur when acquisition error reaches the margin')
    plot_save(FIGURES/'margin_query_flips.pdf')
    return df,summary


def experiment_hybrid_mean_novelty():
    rows=[]
    labels={'OO':('oracle','oracle'),'ON':('oracle','naive'),'NO':('naive','oracle'),'NN':('naive','naive')}
    for family in CFG.families:
        for seed in range(CFG.hybrid_seeds):
            graph=build_graph_instance(family,2000+seed)
            Ls,Ks,_,_=build_raw_geometry(graph,graph.true_weights,CFG.beta)
            _,Kn,_,_=build_raw_geometry(graph,np.ones_like(graph.true_weights),CFG.beta)
            kernels={'oracle':Ks,'naive':Kn}
            for kind in ('aligned','moderate','misaligned'):
                obj=generate_objective(graph,Ls,kind,2000+seed)
                initial=local_initial_design(obj,CFG.initial_count)
                for code,(m,n) in labels.items():
                    sel,reg,auc,final=run_hybrid_policy(kernels[m],kernels[n],obj.values,initial,CFG.budget,CFG.depth)
                    rows.append({'family':family,'seed':seed,'objective':kind,'method':code,
                                 'mean_kernel':m,'novelty_kernel':n,'auc_regret':auc,'final_regret':final})
    df=pd.DataFrame(rows); df.to_csv(RESULTS/'hybrid_mean_novelty_raw.csv',index=False)
    summary=(df.groupby(['objective','method'],as_index=False).agg(auc_median=('auc_regret','median'),auc_mean=('auc_regret','mean'),final_median=('final_regret','median')))
    summary.to_csv(RESULTS/'hybrid_mean_novelty_summary.csv',index=False)
    objectives=['aligned','moderate','misaligned']; methods=['OO','ON','NO','NN']
    plt.figure(figsize=(7.0,4.5))
    width=0.18; x=np.arange(len(objectives))
    for j,method in enumerate(methods):
        vals=[]
        for objective in objectives:
            vals.append(float(summary[(summary.objective==objective)&(summary.method==method)]['auc_median'].iloc[0]))
        plt.bar(x+(j-1.5)*width,vals,width=width,label=method)
    plt.xticks(x,objectives)
    plt.ylabel('Median AUC regret')
    plt.xlabel('Objective class')
    plt.title('Separating surrogate-mean and novelty geometries')
    plt.legend(title='Mean / novelty')
    plot_save(FIGURES/'hybrid_mean_novelty.pdf')
    return df,summary


def spectral_objective(laplacian: np.ndarray, quantile: float, seed: int):
    vals,vecs=eigh(laplacian)
    n=len(vals)
    rng=np.random.default_rng(seed)
    center=int(round(1+quantile*(n-2)))
    indices=np.arange(max(1,center-2),min(n,center+3))
    coeff=rng.normal(size=len(indices))
    coeff/=max(np.linalg.norm(coeff),1e-12)
    f=vecs[:,indices]@coeff
    if len(indices)>=2:
        f+=0.15*vecs[:,indices[0]]*vecs[:,indices[-1]]
    f=f-f.min(); f=f/max(f.max(),1e-12)
    a=vecs.T@f
    centroid=float(np.sum(vals*a*a)/max(np.sum(a*a),1e-14))
    norm2=float(np.sum(np.exp(CFG.beta*vals)*a*a))
    return f,centroid,norm2


def experiment_spectral_alignment():
    rows=[]
    quantiles=(0.03,0.10,0.20,0.35,0.55,0.75,0.92)
    for family in CFG.families:
        for seed in range(CFG.alignment_seeds):
            graph=build_graph_instance(family,3000+seed)
            Ls,Ks,vals,_=build_raw_geometry(graph,graph.true_weights,CFG.beta)
            _,Kn,_,_=build_raw_geometry(graph,np.ones_like(graph.true_weights),CFG.beta)
            rng=np.random.default_rng(7000+seed)
            initial=np.sort(rng.choice(graph.n_nodes,size=CFG.initial_count,replace=False))
            for q in quantiles:
                f,centroid,norm2=spectral_objective(Ls,q,3000+seed+int(100*q))
                _,_,auc_o,fin_o=run_policy(Ks,f,initial,CFG.budget,CFG.depth)
                _,_,auc_n,fin_n=run_policy(Kn,f,initial,CFG.budget,CFG.depth)
                rows.append({'family':family,'seed':seed,'quantile':q,'spectral_centroid':centroid,
                             'rkhs_norm':math.sqrt(norm2),'oracle_auc':auc_o,'naive_auc':auc_n,
                             'oracle_advantage':auc_n-auc_o,'oracle_final':fin_o,'naive_final':fin_n})
    df=pd.DataFrame(rows); df.to_csv(RESULTS/'spectral_alignment_raw.csv',index=False)
    summary=df.groupby('quantile',as_index=False).agg(centroid_median=('spectral_centroid','median'),advantage_median=('oracle_advantage','median'),advantage_mean=('oracle_advantage','mean'),rkhs_norm_median=('rkhs_norm','median'))
    summary.to_csv(RESULTS/'spectral_alignment_summary.csv',index=False)
    corr=spearmanr(df['rkhs_norm'],df['oracle_advantage'])
    pd.DataFrame([{'spearman_rkhsnorm_vs_oracle_advantage':float(corr.statistic),'pvalue':float(corr.pvalue)}]).to_csv(RESULTS/'spectral_alignment_correlation.csv',index=False)
    plt.figure(figsize=(6.7,4.5))
    plt.scatter(df['spectral_centroid'],df['oracle_advantage'],alpha=0.32)
    plt.plot(summary['centroid_median'],summary['advantage_median'],marker='o',linewidth=2,label='Median by band')
    plt.axhline(0,linestyle='--')
    plt.xlabel('Spectral centroid of the objective')
    plt.ylabel('Naive AUC minus oracle AUC')
    plt.title('Spectral smoothness does not order finite-budget advantage')
    plt.legend()
    plot_save(FIGURES/'spectral_alignment.pdf')
    return df,summary


def first_divergence(a: np.ndarray,b: np.ndarray):
    m=min(len(a),len(b))
    neq=np.flatnonzero(a[:m]!=b[:m])
    return int(neq[0]+1) if len(neq) else m+1


def experiment_path_amplification():
    rows=[]
    for family in CFG.families:
        for seed in range(CFG.path_seeds):
            graph=build_graph_instance(family,4000+seed)
            Ls,Ks,_,_=build_raw_geometry(graph,graph.true_weights,CFG.beta)
            obj=generate_objective(graph,Ls,'aligned',4000+seed)
            initial=local_initial_design(obj,CFG.initial_count)
            sel_o,reg_o,auc_o,fin_o=run_policy(Ks,obj.values,initial,CFG.budget,CFG.depth)
            rng=np.random.default_rng(9000+seed)
            direction=rng.normal(size=graph.true_weights.size); direction-=direction.mean(); direction/=max(direction.std(),1e-12)
            for scale in CFG.perturb_scales[:-1]:
                w=graph.true_weights*np.exp(scale*direction); w/=w.mean()
                L,K,_,_=build_raw_geometry(graph,w,CFG.beta)
                sel,reg,auc,fin=run_policy(K,obj.values,initial,CFG.budget,CFG.depth)
                chis=[]; etas=[]; margins=[]; agreements=[]
                for t in range(CFG.initial_count,CFG.budget):
                    hist=sel_o[:t]
                    mask=np.ones(graph.n_nodes,dtype=bool); mask[hist]=False
                    candidates=np.flatnonzero(mask)
                    _,_,go=acquisition(Ks,obj.values,hist,CFG.depth)
                    _,_,gh=acquisition(K,obj.values,hist,CFG.depth)
                    order=candidates[np.argsort(go[candidates],kind='mergesort')]
                    margin=float(go[order[1]]-go[order[0]])
                    eta=float(np.max(np.abs(gh[candidates]-go[candidates])))
                    chi=float(2*eta/margin) if margin>1e-15 else float('inf')
                    xh=deterministic_argmin(gh,candidates)
                    chis.append(chi); etas.append(eta); margins.append(margin); agreements.append(int(xh==int(order[0])))
                rows.append({'family':family,'seed':seed,'scale':scale,
                             'operator_error':relative_spectral_error(L,Ls),
                             'first_divergence':first_divergence(sel_o,sel),
                             'jaccard':len(set(sel_o)&set(sel))/len(set(sel_o)|set(sel)),
                             'auc_gap_abs':abs(auc-auc_o),'final_gap_abs':abs(fin-fin_o),
                             'median_chi':float(np.median(np.asarray(chis)[np.isfinite(chis)])) if np.any(np.isfinite(chis)) else float('inf'),
                             'fixed_history_agreement':float(np.mean(agreements)),
                             'median_acq_error':float(np.median(etas)),'median_margin':float(np.median(margins))})
    df=pd.DataFrame(rows); df.to_csv(RESULTS/'path_amplification_raw.csv',index=False)
    summary=df.groupby('scale',as_index=False).median(numeric_only=True); summary.to_csv(RESULTS/'path_amplification_summary.csv',index=False)
    plt.figure(figsize=(6.7,4.4))
    plt.semilogx(summary['operator_error'],summary['first_divergence'],marker='o')
    plt.xlabel('Relative operator error')
    plt.ylabel('Median first adaptive-query divergence')
    plt.title('Small score perturbations can bifurcate adaptive trajectories')
    plot_save(FIGURES/'path_first_divergence.pdf')
    plt.figure(figsize=(6.7,4.4))
    plt.loglog(summary['operator_error'],summary['auc_gap_abs']+1e-10,marker='o',label='Adaptive AUC-regret gap')
    plt.loglog(summary['operator_error'],summary['median_acq_error']+1e-10,marker='s',label='Fixed-history acquisition error')
    plt.xlabel('Relative operator error')
    plt.ylabel('Median error or regret gap')
    plt.title('Adaptive sampling amplifies decision differences')
    plt.legend()
    plot_save(FIGURES/'path_amplification.pdf')
    return df,summary


def counterexample_values(delta: float = 0.03, w: float = 1.0, beta: float = 1.0, ridge: float = 1e-6, rho: float = 1e-3):
    def L(a,b):
        return np.array([[a+b,-a,-b],[-a,a,0.0],[-b,0.0,b]],dtype=float)
    f=np.array([0.0,-1.0,1.0]); evaluated=np.array([0])
    geoms={
        'oracle':L(w-delta,w+delta),
        'near':L(w+2*delta,w+delta),
        'far':L(w+4*delta,w+6*delta),
    }
    rows=[]
    for name,lap in geoms.items():
        K,_,_=heat_kernel_raw(lap,beta)
        pred,nov=surrogate_novelty(K,evaluated,f[evaluated],ridge)
        c=-1.0
        score=(c-pred)**2/(nov+rho)
        chosen=1 if score[1]<score[2] else 2
        best=min(f[0],f[chosen]); regret=best-f.min()
        rows.append({'geometry':name,'a':-lap[0,1],'b':-lap[0,2],'novelty_1':nov[1],'novelty_2':nov[2],
                     'score_1':score[1],'score_2':score[2],'chosen':chosen,'regret':regret})
    df=pd.DataFrame(rows)
    Ls=geoms['oracle']
    df['distance_to_oracle']=[np.linalg.norm(geoms[name]-Ls,2) for name in df['geometry']]
    df.to_csv(RESULTS/'three_node_counterexample.csv',index=False)
    return df


def main():
    print('Running mechanistic experiments...')
    _,slopes=experiment_perturbation(); print('1/5 perturbation done')
    _,margin_summary=experiment_margins(); print('2/5 margins done')
    _,hybrid_summary=experiment_hybrid_mean_novelty(); print('3/5 hybrid done')
    _,align_summary=experiment_spectral_alignment(); print('4/5 alignment done')
    _,path_summary=experiment_path_amplification(); print('5/5 path done')
    counter=counterexample_values()
    headline={
        'median_kernel_slope':float(slopes[slopes.response=='kernel_error'].slope.median()),
        'median_novelty_slope':float(slopes[slopes.response=='novelty_error'].slope.median()),
        'median_acquisition_slope':float(slopes[slopes.response=='acquisition_error'].slope.median()),
        'margin_bins':margin_summary.to_dict(orient='records'),
        'hybrid':hybrid_summary.to_dict(orient='records'),
        'alignment':align_summary.to_dict(orient='records'),
        'path':path_summary.to_dict(orient='records'),
        'counterexample':counter.to_dict(orient='records'),
    }
    import json
    (RESULTS/'headline_summary.json').write_text(json.dumps(headline,indent=2),encoding='utf-8')
    print('Completed.')


if __name__=='__main__':
    main()
