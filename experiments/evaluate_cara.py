"""Run after independent labeling; does not modify application or input CSVs."""
import sys, ast, re
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from statsmodels.stats.proportion import proportion_confint
from sklearn.metrics import cohen_kappa_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'data'; OUT=ROOT/'results'
# Reuse exact pure simple-query function without loading backend embeddings.
tree=ast.parse((ROOT/'cara_backend.py').read_text(encoding='utf-8-sig'))
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='is_simple_query')
ns={'re':re}; exec(compile(ast.Module(body=[fn],type_ignores=[]),'backend_rule','exec'),ns)
simple=ns['is_simple_query']
def norm(q): return ' '.join(str(q).lower().split())
def evaluate(name, sim, labels, df):
    y=df.small_sufficient.to_numpy(int); rows=[]; curves=[]
    for i,q in enumerate(df['query']):
        valid=np.flatnonzero(np.isfinite(sim[i])); idx=valid[np.argsort(-sim[i,valid],kind='stable')[:3]]
        if len(idx)<3: raise ValueError('Insufficient eligible neighbors')
        s=np.array([round(float(sim[i,j]),3) for j in idx]); w=np.maximum(s,0)
        R=float(w@labels[idx]/w.sum()) if w.sum()>0 else .5
        E=float(s.mean()); F=float(np.clip(.6*s.max()+.4*E,0,1)); S=max(0,1-F/.4)
        B=float(np.clip(.6*R+.4*E,0,1)); C=float(np.clip((.6*R+.4*E)*(1-S),0,1)); easy=simple(q)
        gate=E>=.4; kth=float(np.clip(s.min(),0,1)); sk=max(0,1-kth/.4)
        pred={'Always_SMALL':True,'Always_MEDIUM':False,'kNN':R>=.5,'CARA_no_shift':easy or (gate and B>=.7),'CARA_no_simple':gate and S==0 and C>=.7,'CARA_kth':easy or (gate and sk==0 and B*(1-sk)>=.7),'CARA_full':easy or (gate and S==0 and C>=.7)}
        rule='simple_query' if easy else 'min_evidence' if not gate else 'distribution_shift' if S>0 else 'threshold_pass' if C>=.7 else 'threshold_fail'
        rows.append(dict(query_id=df.iloc[i].query_id,query=q,label=y[i],R=R,E=E,F=F,S=S,C=C,base=B,fired_rule=rule,**{k:int(v) for k,v in pred.items()}))
    d=pd.DataFrame(rows); d.to_csv(OUT/f'{name}_predictions.csv',index=False)
    summary=[]
    for k in pred:
        p=d[k].to_numpy(); correct=int((p==y).sum()); lo,hi=proportion_confint(correct,len(y),method='wilson'); selected=int(p.sum())
        summary.append(dict(method=k,n=len(y),routing_accuracy=correct/len(y),ci_low=lo,ci_high=hi,small_coverage=p.mean(),unsafe_small_rate=((p==1)&(y==0)).mean(),small_sufficiency=((p==1)&(y==1)).sum()/selected if selected else np.nan))
    out=pd.DataFrame(summary); out.to_csv(OUT/f'{name}_results.csv',index=False); print(name,'\n',out.to_string(index=False)); print(d.fired_rule.value_counts())
    for method,col in [('CARA','C'),('No_shift','base'),('kNN','R')]:
        for t in np.linspace(0,1,21):
            p=d[col].to_numpy()>=t; curves.append(dict(method=method,threshold=t,coverage=p.mean(),routing_accuracy=(p==y).mean()))
    c=pd.DataFrame(curves); c.to_csv(OUT/f'{name}_coverage_curve.csv',index=False)
    fig,ax=plt.subplots();
    for method,g in c.groupby('method'): ax.plot(g.coverage,g.routing_accuracy,marker='.',label=method)
    ax.set(xlabel='Small-model coverage',ylabel='Routing agreement',title=f'{name}: confidence-only threshold sweep'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/f'{name}_coverage.png',dpi=200); fig.savefig(OUT/f'{name}_coverage.pdf'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4)); ax.bar(out.method,out.routing_accuracy); ax.set_ylim(0,1); ax.set_ylabel('Routing agreement'); ax.tick_params(axis='x',rotation=35); fig.tight_layout(); fig.savefig(OUT/f'{name}_comparison.png',dpi=200); plt.close(fig)
def main():
    df=pd.read_csv(DATA/'benchmark_for_labeling.csv'); cols=['small_sufficient_A','small_sufficient_B','small_sufficient']
    if len(df)<50 or df.query_id.duplicated().any() or df['query'].map(norm).duplicated().any(): raise ValueError('Need at least 50 unique labeled queries')
    for col in cols:
        df[col]=pd.to_numeric(df[col],errors='coerce')
        if not df[col].isin([0,1]).all(): raise ValueError(f'Complete independent and consensus labels in {col} first')
    OUT.mkdir(exist_ok=True); a,b=df[cols[0]],df[cols[1]]
    (OUT/'kappa.txt').write_text(f'N={len(df)}\nDisagreements={(a!=b).sum()}\nCohen kappa={cohen_kappa_score(a,b)}\n',encoding='utf-8')
    model=SentenceTransformer('all-MiniLM-L6-v2',device='cpu'); x=model.encode(df['query'].tolist(),normalize_embeddings=True,show_progress_bar=True); sim=x@x.T; np.fill_diagonal(sim,-np.inf)
    evaluate('loo',sim,df.small_sufficient.to_numpy(int),df)
    h=pd.read_csv(DATA/'evaluated_routing_data.csv'); h=h[h['query'].notna()].copy(); h.small_sufficient=pd.to_numeric(h.small_sufficient,errors='coerce'); h=h[h.small_sufficient.isin([0,1])]; h=h[~h['query'].map(norm).isin(set(df['query'].map(norm)))]; z=model.encode(h['query'].tolist(),normalize_embeddings=True,show_progress_bar=True)
    evaluate('heldout_history',x@z.T,h.small_sufficient.to_numpy(int),df)
    print('Done. Historical label provenance and semantic overlap require separate audit. Wilson intervals are descriptive for dependent LOO folds. Routing agreement is not answer accuracy.')
if __name__=='__main__': main()
