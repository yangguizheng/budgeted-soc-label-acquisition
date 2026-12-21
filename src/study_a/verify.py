"""Separate pandas implementation for Study A predictions, plus post-hoc cross-source coverage checks."""
from model import *
from pilot_r2_epita import build_epita_features_for_support
from sklearn.metrics import f1_score
import time
def guide():
    train,voc=load()
    prior=np.bincount(train.y)/len(train)
    train['cat_code']=voc['cat'].get_indexer(train.cat)
    def split(df,m):
        ranks=df.groupby('OrgId').cumcount()
        ts=df[ranks==m-1].set_index('OrgId').ts_first
        return df.ts_first<=df.OrgId.map(ts)
    b=lgb.Booster(model_file='cache/base0.txt')
    mod=lgb.Booster(model_file='cache/main0.txt')
    rows=[]; bridge=[]
    for v in ['V1','V2','V3']:
        z=pd.read_parquet(C/f'{v}.parquet')
        z['cat_code']=voc['cat'].get_indexer(z.cat)
        z['n_alerts']=z['n_rows']=1
        assert not set(z.OrgId)&set(train.OrgId)
        enc=pd.DataFrame({c:pd.Categorical(z[c],categories=voc[c]).codes for c in F})
        pp=b.predict(enc,num_threads=4)
        saved=pd.read_parquet(f'out/{v}_0_pred.parquet')
        common=set(saved.loc[saved.M==100,'org'])
        for m,s in saved.groupby('M'):
            per=10 if v=='V3' else 30
            source=train[train.groupby('OrgId').OrgId.transform('size')>=m+30]
            test=z[z.groupby('OrgId').OrgId.transform('size')>=m+per]
            h=source[split(source,m)]
            mask=split(test,m)
            a=test[mask]; q=test[~mask].groupby('OrgId').head(per)
            assert set(q.index)==set(s.ix)
            def norm(d):
                tab=pd.crosstab(d.OrgId,d.cat_code).reindex(columns=list(range(len(voc['cat'])))+[-1],fill_value=0)
                A=np.ascontiguousarray(tab.div(tab.sum(1),axis=0).values)
                return np.stack([v/np.linalg.norm(v) for v in A]),tab.index
            T,ti=norm(h);E,ei=norm(a)
            mix=pd.crosstab(source.OrgId,source.y,normalize='index').loc[ti].values
            nn=dict(zip(ei,mix[np.argsort(-(E@T.T),axis=1,kind='stable')[:,:20]].mean(1)))
            ref=s.set_index('ix').loc[q.index]
            for pol,cols in [('early',['eb','ef','et']),('late',['lb','lf','lt'])]:
                group=a.groupby('OrgId')
                sel=group.head(10) if pol=='early' else group.tail(10)
                u=build_epita_features_for_support(sel,q,pp[q.index],nn,prior,10)
                out=mod.predict(u,num_threads=4)
                np.testing.assert_allclose(out,ref[cols],atol=1e-10,rtol=0)
                assert (ref[pol].values==out.argmax(1)).all()
                print(v,m,pol,len(out),'match',flush=True)
            if common:
                c=s[s.org.isin(common)]
                vals=[100*f1_score(c.truth,c[r],average='macro') for r in ['early','late']]
                rows.append([v,m,len(common),len(c),*vals,vals[1]-vals[0]])
            for col in ['early','late']:
                bridge.append([v,m,col,len(s),s['hit_'+col].mean()*100])
    pd.DataFrame(rows,columns=['cohort','M','orgs','queries','early','late','diff']).to_csv('summary/posthoc_common.csv',index=False)
    return bridge
def external(bridge):
    x=pd.read_parquet(C/'nad.parquet')
    x['hour']=x.UNIXtime//3600
    for m in [20,100]:
        slim=x[x.groupby('hour').hour.transform('size')>=m+30]
        ts=slim[slim.groupby('hour').cumcount()==m-1].set_index('hour').UNIXtime
        active=slim.UNIXtime<=slim.hour.map(ts)
        s=slim[active]
        q=slim[~active].groupby('hour').head(30)
        agg=pd.read_parquet(f'out/nad{m}.parquet')
        for col,pol in [('early','earliest'),('late','latest')]:
            h=s.groupby('hour').head(10) if col=='early' else s.groupby('hour').tail(10)
            def ratio(keys):
                return q[keys].join(h.groupby(keys).Label.mean().rename('mean'),on=keys)['mean']
            hit=ratio(['hour','SignatureID'])
            score=hit.fillna(ratio(['hour','Proto'])).fillna(ratio(['hour']))
            assert not score.isna().any()
            mat=np.bincount(q.Label*2+(score>.5),minlength=4)
            np.testing.assert_array_equal(mat,agg[agg.policy==pol][['c0','c1','c2','c3']].sum().values)
            bridge.append(['V4',m,col,len(q),hit.notna().mean()*100])
            print('V4',m,pol,len(q),'match',flush=True)
    pd.DataFrame(bridge,columns=['cohort','M','selection','queries','hit_pct']).to_csv('summary/posthoc_bridge.csv',index=False)
external(guide())
print('PASS')
