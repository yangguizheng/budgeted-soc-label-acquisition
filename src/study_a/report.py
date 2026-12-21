from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,confusion_matrix
from functools import lru_cache
out=Path('out'); root=Path('summary')
names=['f1','recall','accuracy','miss_k','false_k','precision']
scores=[];paired=[];perm=[];stability=[];op=[];decomp=[];diag=[];flow=[]
@lru_cache(maxsize=12)
def W(n):
    return np.random.default_rng(20261218).multinomial(n,np.ones(n)/n,2000).astype(float)
def metric(z):
    nc=int(np.sqrt(z.shape[-1]))
    c=z.reshape(*z.shape[:-1],nc,nc)
    tp=c.diagonal(axis1=-1,axis2=-2)
    yt=c.sum(-1); yp=c.sum(-2); n=yt.sum(-1)
    return np.stack([(200*tp/np.maximum(1,yt+yp)).mean(-1),100*tp[...,-1]/np.maximum(1,yt[...,-1]),
       100*tp.sum(-1)/n,1000*(yt[...,-1]-tp[...,-1])/n,1000*(yp[...,-1]-tp[...,-1])/n,
       100*tp[...,-1]/np.maximum(1,yp[...,-1])],-1)
def val(z):return metric(z.sum(0)).mean(0)
def bs(z):
    n,d,c=z.shape
    return metric((W(n)@z.reshape(n,-1)).reshape(2000,d,c)).mean(1)
def group(v,a):
    ext=v=='V4'
    nc=2 if ext else 3
    cm=[f'c{i}' for i in range(nc**2)]
    for (m,k,model),g in a.groupby(['M','k','model']):
        tag=dict(cohort=v,M=m,k=k,model=model)
        mats={}; ids={}; draws={}
        for pol,h in g.groupby('policy'):
            h=h.sort_values(['org','draw'])
            assert not h.duplicated(['org','draw']).any()
            n=h.org.nunique(); d=h.draw.nunique()
            assert len(h)==n*d
            ids[pol]=h.org.unique()
            z=h[cm].to_numpy().reshape(n,d,-1)
            assert (z.reshape(n,d,nc,nc).sum(3)==z.reshape(n,d,nc,nc)[:,:1].sum(3)).all()
            mats[pol]=z
            if pol.startswith('null'): continue
            s=metric(z.sum(0))
            scores.append(dict(**tag,policy=pol,units=n,queries=int(z[:,0].sum()),draws=d,f1_sd=s[:,0].std(),**dict(zip(names,s.mean(0)))))
        def compare(l,r,label=None,idx=None):
            if l not in mats or r not in mats: return
            assert np.array_equal(ids[l],ids[r])
            x=mats[l]; y=mats[r]
            if idx is not None: x=x[idx];y=y[idx]
            assert np.array_equal(x[:,0].reshape(-1,nc,nc).sum(-1),y[:,0].reshape(-1,nc,nc).sum(-1))
            diff=val(x)-val(y)
            if idx is None:
                for p in [l,r]:
                    if p not in draws: draws[p]=bs(mats[p])
                boot=draws[l]-draws[r]
            else: boot=bs(x)-bs(y)
            bounds=np.percentile(boot,[2.5,97.5],axis=0)
            da=np.round(metric(x)[:,:,2].mean(1)-metric(y)[:,:,2].mean(1),9)
            paired.append(dict(**tag,pair=label or l+'-'+r,units=len(x),queries=int(x[:,0].sum()),f1_l=val(x)[0],f1_r=val(y)[0],
                              **dict(zip(names,diff)),**{name+suf:bounds[j,t] for t,name in enumerate(names) for j,suf in enumerate(['_lo','_hi'])},
                              win=(da>0).sum(),loss=(da<0).sum(),tie=(da==0).sum()))
        for l,r in [('latest','earliest'),('quota','latest'),('quota','random'),('latest','kcenter'),('latest','spaced'),('latest','random'),('latest','entropy'),('tail_random','head_random'),('tail_quota','head_quota'),('tail_random','span_random'),('matched_late','matched_early')]:
            compare(l,r)
        if 'matched_early' in mats:
            compare('latest','earliest','unmatched_same_orgs',np.isin(ids['latest'],ids['matched_early']))
        if 'null_early' in mats:
            z=metric(mats['null_late'].sum(0))[:,0]-metric(mats['null_early'].sum(0))[:,0]
            real=val(mats['latest'])[0]-val(mats['earliest'])[0]
            perm.append(dict(**tag,real=real,mean=z.mean(),sd=z.std(),lo=np.percentile(z,2.5),hi=np.percentile(z,97.5),one_tail=(1+(z>=real).sum())/(1+len(z))))
def check(v):
    a=pd.read_parquet(out/f'{v}_0_counts.parquet')
    counts=[f'c{i}' for i in range(9)]
    group(v,a)
    for i in range(5):
        frame=a if i==0 else pd.read_parquet(out/f'{v}_{i}_counts.parquet')
        for m,g in frame.query('model=="main" and k==10 and policy in ["latest","earliest"]').groupby('M'):
            b=g.groupby('policy')[counts].sum()
            d=metric(b.loc['latest'].values)-metric(b.loc['earliest'].values)
            stability.append(dict(cohort=v,M=m,seed=20261218+i,**dict(zip(names,d))))
    z=pd.read_parquet(out/f'{v}_0_pred.parquet')
    q=pd.read_parquet(out/f'{v}_0_diag.parquet')
    s=pd.read_parquet(out/f'{v}_0_chosen.parquet')
    assert (z.truth==pd.read_parquet('cache/'+v+'.parquet').y.to_numpy()[z.ix]).all()
    for r in s.itertuples():
        st=list(map(int,r.indices.split(',')))
        assert len(set(st))==len(st)==10 and 0<=min(st) and max(st)<r.n_history
    cut=json.load(open('cache/thresholds.json'))
    for m,t in z.groupby('M'):
        assert t.ix.is_unique
        tp=t.truth==2
        flow.append(dict(cohort=v,M=m,orgs=t.org.nunique(),queries=len(t),attacks=tp.sum(),same_second_orgs=t.loc[t.n>m].org.nunique(),min_queries=t.groupby('org').size().min()))
        for pol,col,sc in [('earliest','early','et'),('latest','late','lt')]:
            cm=confusion_matrix(t.truth,t[col],labels=[0,1,2])
            checks=a[(a.M==m)&(a.k==10)&(a.model=='main')&(a.policy==pol)]
            assert np.array_equal(cm.ravel(),checks[counts].sum().values)
            np.testing.assert_allclose(100*f1_score(t.truth,t[col],labels=[0,1,2],average='macro'),metric(cm.ravel())[0])
            d=q[(q.M==m)&(q.policy==pol)]
            diag.append(dict(cohort=v,M=m,policy=pol,orgs=len(d),title_hit=100*d.hit.sum()/len(t),agreement=100*d.agree.sum()/d.hit.sum(),tv=d.tv.mean()))
            for point,pred in [('default',t[col]==2),('dev80',t[sc]>=cut[pol])]:
                if point=='dev80' and m!=20: continue
                op.append(dict(cohort=v,M=m,policy=pol,point=point,queries=len(t),attacks=tp.sum(),recall=100*pred[tp].mean(),miss=(tp&~pred).sum(),false=(~tp&pred).sum(),miss_k=1000*(tp&~pred).mean(),false_k=1000*(~tp&pred).mean()))
        for (e,l),b in t.groupby(['hit_early','hit_late']):
            ea=b.early==b.truth; la=b.late==b.truth
            decomp.append(dict(cohort=v,M=m,hit_early=e,hit_late=l,n=len(b),old_accuracy=ea.mean()*100,new_accuracy=la.mean()*100,net=int(la.sum()-ea.sum()),pp=100*(la.sum()-ea.sum())/len(t)))
    print(v,'checked',len(a),len(z),flush=True)
for v in ['V1','V2','V3']:check(v)
nd=pd.concat([pd.read_parquet(out/f'nad{m}.parquet') for m in [20,100]])
nd['model']='signature';nd['k']=10
group('V4',nd)
for m,g in nd.query('policy=="earliest"').groupby('M'):
    flow.append(dict(cohort='V4',M=m,orgs=1,blocks=g.org.nunique(),hours=g.hours.sum(),queries=g[['c0','c1','c2','c3']].values.sum(),important=(g.c2+g.c3).sum()))
for name,arr in [('metrics',scores),('paired',paired),('order_null',perm),('seeds',stability),('operating',op),('hits',decomp),('diagnostics',diag),('flow',flow)]:
    pd.DataFrame(arr).to_csv(root/(name+'.csv'),index=False,float_format='%.9f')
primary=pd.DataFrame(paired).query('cohort=="V1" and M==20 and k==10 and model=="main" and pair=="latest-earliest"').iloc[0]
decision=dict(passed=bool(primary.f1>=1 and primary.f1_lo>0),primary=primary.to_dict())
(root/'decision.json').write_text(json.dumps(decision,indent=2))
print(decision)
