"""Recompute primary EpiTA-S predictions with the older pandas feature builder."""
from base import *
sys.path.insert(0,'../code')
from pilot_r2_epita import build_epita_features_for_support
from sklearn.metrics import f1_score
x=data('snap')
x['n_rows']=x['n_alerts']=1
x['rank']=x.groupby('OrgId').cumcount()
cut=x[x['rank']==19].set_index('OrgId').ts_first
a=x[x.ts_first<=x.OrgId.map(cut)]
b=x[x.ts_first>x.OrgId.map(cut)].groupby('OrgId').head(30)
assert (a.groupby('OrgId').ts_first.max()<b.groupby('OrgId').ts_first.min()).all()
assert len(b)==27719
out=[]
for f in range(5):
    tr=x.fold!=f
    cats=sorted(x.loc[tr,'cat'].unique())
    h=a.copy()
    h['cat_code']=h.cat.map(dict(zip(cats,range(len(cats))))).fillna(-1).astype(int)
    profile=pd.crosstab(h.OrgId,h.cat_code).sort_index().reindex(columns=list(range(len(cats)))+([-1] if h.cat_code.min()<0 else []))
    freq=np.ascontiguousarray(profile.div(profile.sum(axis=1),axis=0).values)
    z=pd.DataFrame(freq/np.linalg.norm(freq,axis=1,keepdims=True),index=profile.index)
    mix=pd.crosstab(x.loc[tr,'OrgId'],x.loc[tr,'y'],normalize='index').sort_index()
    query=b[b.fold==f].copy()
    query['cat_code']=query.cat.map(dict(zip(cats,range(len(cats))))).fillna(-1).astype(int)
    sims=z.dot(z.loc[mix.index].T).loc[query.OrgId.unique()]
    nn={o:mix.loc[v.nlargest(20,keep='first').index].mean().values for o,v in sims.iterrows()}
    prior=x.loc[tr,'y'].value_counts(normalize=True).sort_index().values
    base=np.load(f'cache/snap_{f}.npz')
    pred0=pd.DataFrame(base['prob'],index=base['idx']).loc[query.index].values
    m=lgb.Booster(model_file=f'cache/snap{f}_early.txt')
    saved=pd.read_parquet(f'out/snap{f}_primary.parquet').query('model=="early"')
    for pol in ['earliest','latest']:
        g=h[h.fold==f].groupby('OrgId')
        sup=g.head(10) if pol=='earliest' else g.tail(10)
        assert len(sup)==query.OrgId.nunique()*10 and not set(sup.index)&set(query.index)
        feat=build_epita_features_for_support(sup,query,pred0,nn,prior,10)
        pred=m.predict(feat,num_threads=4)
        s=saved[saved.policy==pol].set_index('query').loc[query.index]
        assert (s.org==query.OrgId).all() and (s.y==query.y).all()
        np.testing.assert_array_equal(s.pred,pred.argmax(1))
        np.testing.assert_allclose(s.tp_score,pred[:,2],atol=1e-10,rtol=0)
        out.append(s)
    print('fold checked',f,len(query),flush=True)
v=pd.concat(out)
for pol,g in v.groupby('policy'):
    print(pol,len(g),f1_score(g.y,g.pred,average='macro')*100)
print('PASS: all 55438 predictions and TP scores match.')
