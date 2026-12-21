import json,sys
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb
R3=Path('../study_a_dev')
sys.path.insert(0,str(R3))
from replay import features,match,decisions,draw,coverage_order,SEED,PAR,data,MS,KS
C=Path('cache')
F=['title','det','cat']
ablations={'main':38,'no_title':25,'no_title_det':18,'org_only':11}
def columns(name):
    return np.r_[0:ablations[name],32:38] if name!='main' else np.arange(38)
def load():
    x=data('snap')
    voc={}
    for col in F:
        cnt=x[col].value_counts()
        voc[col]=pd.Index(sorted(cnt[cnt>=(1 if col=='cat' else 10)].index))
    return x,voc
def encode(x,voc):
    return pd.DataFrame({c:voc[c].get_indexer(x[c]).astype('int32') for c in F})
def fields(x,voc):
    a=x[F].copy()
    a['cat']=voc['cat'].get_indexer(x.cat)
    return a.to_numpy(int),x.y.to_numpy(int),np.ones((len(x),2),np.float32)
def windows(x,m,span=30):
    ts=x.ts_first.to_numpy()
    for o,ix in x.groupby('OrgId',sort=True).indices.items():
        if len(ix)<m+span: continue
        k=np.searchsorted(ts[ix],ts[ix[m-1]],side='right')
        if k>=len(ix): continue
        assert ts[ix[k]]>ts[ix[k-1]]
        yield int(o),ix[:k],ix[k:],ix
def profile(a,h,n):
    v=np.bincount(np.where(a[h,2]<0,n,a[h,2]),minlength=n+1)/len(h)
    return v/np.linalg.norm(v)
def neighbor(A,ref,ids=None):
    sim=A@ref['profiles'].T
    if ids is not None: sim[ids[:,None]==ref['ids'][None,:]]=-np.inf
    top=np.argsort(-sim,axis=1,kind='stable')[:,:20]
    if ids is not None: assert not (ref['ids'][top]==ids[:,None]).any()
    return ref['mix'][top].mean(1)
def episodes():
    x,voc=load()
    a,y,scale=fields(x,voc)
    p=np.full((len(x),3),np.nan)
    for i in range(5):
        t=np.load(R3/f'cache/snap_{i}.npz')
        assert np.array_equal(np.where(x.fold==i)[0],t['idx'])
        p[t['idx']]=t['prob']
    assert np.allclose(p.sum(1),1)
    prior=np.bincount(y,minlength=3)/len(y)
    Z=[]; Y=[]; O=[]
    for m in MS:
        win=list(windows(x,m))
        ids=np.array([r[0] for r in win])
        A=np.stack([profile(a,h,len(voc['cat'])) for _,h,_,_ in win])
        mix=np.array([np.bincount(y[ix],minlength=3)/len(ix) for _,_,_,ix in win])
        ref=dict(ids=ids,profiles=A,mix=mix,prior=prior)
        np.savez(C/f'ref{m}.npz',**ref)
        near=neighbor(A,ref,ids)
        for (o,h,q,_),nbr in zip(win,near):
            q=q[:30]
            for k in KS:
                Z.append(features(h,q,np.arange(k)[None,:],a,y,p,prior,nbr,scale)[0])
                Y.append(y[q]); O.extend([o]*len(q))
    assert set(O)==set(x.OrgId)
    np.savez(C/'episodes.npz',z=np.vstack(Z),y=np.concatenate(Y),o=np.asarray(O))
    # Freeze operating thresholds from Study A development OOF outputs.
    pp=pd.concat([pd.read_parquet(R3/f'out/snap{i}_primary.parquet') for i in range(5)])
    v=pp[(pp.model=='early')&(pp.y==2)]
    cut=v.groupby('policy').tp_score.quantile(.2).to_dict()
    (C/'thresholds.json').write_text(json.dumps(cut))
    print('train episodes',len(O),len(set(O)),cut)
def fit(i):
    seed=SEED+i
    params=dict(PAR,seed=seed)
    x,voc=load()
    b=lgb.train(params,lgb.Dataset(encode(x,voc),x.y,categorical_feature=F),160)
    b.save_model(str(C/f'base{i}.txt'))
    u=np.load(C/'episodes.npz')
    z,y,o=u['z'],u['y'],u['o']
    ids=np.unique(o)
    va=np.isin(o,np.random.default_rng(seed).choice(ids,len(ids)//10,replace=False))
    for mode in ablations if i==0 else ['main']:
        cols=columns(mode); t=z[:,cols]
        d=lgb.Dataset(t[~va],label=y[~va],categorical_feature=[int(np.flatnonzero(cols==35)[0])])
        valid=lgb.Dataset(t[va],label=y[va],reference=d)
        model=lgb.train(params,d,400,valid_sets=[valid],callbacks=[lgb.early_stopping(35,verbose=False)])
        model.save_model(str(C/f'{mode}{i}.txt'))
        print(i,mode,model.best_iteration,va.sum(),flush=True)
if __name__=='__main__':
    if len(sys.argv)==1: episodes()
    else: fit(int(sys.argv[1]))
