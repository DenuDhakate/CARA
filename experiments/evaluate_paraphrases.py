"""Paired paraphrase evaluation, using labeled benchmark history and excluding each original."""
import ast, re
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'data'; OUT=ROOT/'results'

def main():
    df=pd.read_csv(DATA/'benchmark_for_labeling.csv')
    p=pd.read_csv(DATA/'paraphrases.csv')
    if df.query_id.duplicated().any() or p.query_id.duplicated().any() or set(df.query_id)!=set(p.query_id):
        raise ValueError('Exactly one paraphrase per benchmark query required')
    df=df.merge(p[['query_id','paraphrase']],on='query_id',validate='one_to_one')
    y=pd.to_numeric(df.small_sufficient,errors='coerce')
    if len(df)<50 or not y.isin([0,1]).all(): raise ValueError('Complete benchmark consensus labels first')
    norm=lambda s:' '.join(str(s).lower().split())
    if df.paraphrase.isna().any() or any(not norm(b) or norm(a)==norm(b) for a,b in zip(df['query'],df.paraphrase)):
        raise ValueError('Every paraphrase must be nonempty and different from its original')
    tree=ast.parse((ROOT/'cara_backend.py').read_text(encoding='utf-8-sig'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='is_simple_query')
    ns={'re':re}; exec(compile(ast.Module(body=[fn],type_ignores=[]),'backend_rule','exec'),ns)
    simple=ns['is_simple_query']
    model=SentenceTransformer('all-MiniLM-L6-v2',device='cpu')
    x=model.encode(df['query'].tolist(),normalize_embeddings=True); z=model.encode(df.paraphrase.tolist(),normalize_embeddings=True)
    a=x@x.T; b=z@x.T; np.fill_diagonal(a,-np.inf); np.fill_diagonal(b,-np.inf)
    labels=y.to_numpy(int)
    def route(q,scores):
        idx=np.argsort(-scores,kind='stable')[:3]; s=np.round(scores[idx].astype(float),3); w=np.maximum(s,0)
        R=float(w@labels[idx]/w.sum()) if w.sum()>0 else .5
        E=float(s.mean()); F=float(np.clip(.6*s.max()+.4*E,0,1)); S=max(0,1-F/.4)
        C=float(np.clip((.6*R+.4*E)*(1-S),0,1))
        small=simple(q) or (E>=.4 and S==0 and C>=.7)
        return C,'SMALL' if small else 'MEDIUM'
    rows=[]
    for i,r in df.iterrows():
        c1,r1=route(r['query'],a[i]); c2,r2=route(r.paraphrase,b[i]); rows.append(dict(query_id=r.query_id,query=r['query'],paraphrase=r.paraphrase,C_orig=c1,C_para=c2,route_orig=r1,route_para=r2,flip=int(r1!=r2),abs_confidence_change=abs(c1-c2)))
    d=pd.DataFrame(rows); OUT.mkdir(exist_ok=True); d.to_csv(OUT/'paraphrase_results.csv',index=False)
    summary=f'N={len(d)}\nRoute flips={d.flip.sum()}\nConsistency={1-d.flip.mean():.4f}\nMean absolute confidence change={d.abs_confidence_change.mean():.4f}\nPaired leave-one-out history; paraphrases require human semantic verification.\n'
    (OUT/'paraphrase_summary.txt').write_text(summary,encoding='utf-8'); print(summary)
if __name__=='__main__': main()
