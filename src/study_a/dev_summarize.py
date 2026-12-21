from base import *
from sklearn.metrics import f1_score,recall_score,confusion_matrix
from functools import lru_cache
A=Path('summary')
A.mkdir(exist_ok=True)
REF=json.loads(Path('reference.json').read_text())
names=['f1','recall','bp_f1','fp_f1','tp_f1','miss_per1000','false_escalations_per1000','accuracy']
cm=[f'c{i}' for i in range(9)]
def metrics(z):
    c=z.reshape(*z.shape[:-1],3,3)
    diag=c.diagonal(axis1=-1,axis2=-2)
    r=c.sum(-1); b=c.sum(-2); n=r.sum(-1)
    f=200*diag/np.maximum(1,r+b)
    return np.stack([f.mean(-1),100*diag[...,2]/np.maximum(1,r[...,2]),*np.moveaxis(f,-1,0),
                     1000*(r[...,2]-diag[...,2])/n,1000*(b[...,2]-diag[...,2])/n,100*diag.sum(-1)/n],-1)
def score(z): return metrics(z.sum(0)).mean(0)
@lru_cache(None)
def weights(n):
    return np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,2000).astype(float)
def boot(z):
    n=len(z)
    return metrics((weights(n)@z.reshape(n,-1)).reshape(2000,-1,9))[:,:,:2].mean(1)
def read(v,key):
    return pd.concat([pd.read_parquet(f'out/{v}{j}_{key}.parquet') for j in range(5)],ignore_index=True)
def mapping(v): return dict(zip(names,v))
def calc(v):
    g=read(v,'counts')
    d=read(v,'diag')
    ps=read(v,'primary')
    sel=read(v,'selection')
    expected=pd.read_csv(R/'folds.csv').query('partition=="A"').set_index('OrgId').fold
    assert (g.org.map(expected)==g.fold).all()
    sig=['org','M','k','policy','draw']
    assert not g.duplicated(sig+['model']).any() and not d.duplicated(sig).any()
    assert (g[cm].sum(axis=1)==g.queries).all()
    assert (g.groupby(['org','M']).queries.nunique()==1).all()
    assert not sel.duplicated(sig).any()
    for rec in sel.itertuples():
        ix=list(map(int,rec.indices.split(',')))
        assert len(set(ix))==len(ix)==10 and min(ix)>=0 and max(ix)<rec.candidates
    g=g.merge(d[sig+['hits']],on=sig,how='left',validate='m:1')
    assert g.hits.notna().all()
    for (m,k,pol),a in d.groupby(['M','k','policy']):
        dg.append(dict(version=v,M=m,k=k,policy=pol,orgs=a.org.nunique(),title_hit=100*a.hits.sum()/a.queries.sum(),
           match_agree=100*a.agrees.sum()/max(1,a.hits.sum()),lag=a.lag.mean(),tv_candidate=a.tv_candidate.mean(),tv_query=a.tv_query.mean(),tv_cq=a.tv_cq.mean()))
    for (model,m,k),a in g.groupby(['model','M','k']):
        meta=dict(version=v,model=model,M=m,k=k)
        org=a.groupby('org')[['queries','fold','common']].first().sort_index()
        n=len(org)
        assert n=={20:924,50:711,100:519}[m]
        assert org.queries.sum()=={20:27719,50:21330,100:15570}[m]
        common=org.common.to_numpy()==1
        assert common.sum()==519
        drop=np.argsort(-org.queries.to_numpy(),kind='stable')[10:]
        mats={}; scores={}; bootstraps={}
        for pol,b in a.groupby('policy'):
            b=b.sort_values(['org','draw'])
            count=1 if pol in ['earliest','latest','entropy','coverage','FW_DRU','spaced'] else 10
            assert np.array_equal(b.org,np.repeat(org.index.values,count))
            assert np.array_equal(b.draw,np.tile(np.arange(count),n))
            z=b[cm].to_numpy().reshape(n,count,9)
            mats[pol]=z
            if pol!='earliest' and 'earliest' in mats:
                assert (z.reshape(n,count,3,3).sum(-1)==mats['earliest'].reshape(n,1,3,3).sum(-1)).all()
            val=score(z)
            scores[pol]=val
            if k==10 or pol in ['latest','earliest']: bootstraps[pol]=boot(z)
            extra=metrics(z.sum(0))
            result.append(dict(**meta,policy=pol,orgs=n,queries=org.queries.sum(),**mapping(val),
                f1_draw_sd=extra[:,0].std(),f1_min=extra[:,0].min(),f1_max=extra[:,0].max(),recall_draw_sd=extra[:,1].std(),
                common_f1=score(z[common])[0],common_recall=score(z[common])[1],
                unmatched_error=100*b.unmatched_errors.sum()/max(1,b.queries.sum()-b.hits.sum()),
                org_accuracy=metrics(z)[:,:,7].mean()))
            if model=='C6' and k==10 and pol in ['earliest','latest','coverage','random','spaced','balanced','quota']:
                orgref=REF[{20:'next30',50:'50next30',100:'100next30'}[m]]['f1_recall'][pol]
                np.testing.assert_allclose(val[:2],orgref,atol=1e-9,rtol=0)
            if pol in ['earliest','latest','random','quota','spaced','head_random','tail_random']:
                for fold in range(5):
                    mask=org.fold.to_numpy()==fold
                    byfold.append(dict(**meta,policy=pol,fold=fold,orgs=mask.sum(),**mapping(score(z[mask]))))
        assert len(mats)==(9 if v=='snap' else 5)+(6 if m==100 else 0)
        pairs=[('latest','earliest'),('quota','latest'),('quota','random'),('quota','spaced'),('latest','random'),('random','earliest'),('spaced','earliest'),('quota','earliest')]
        if m==100:
            pairs.extend([(x+'_'+p,y+'_'+p) for p in ['random','quota'] for x,y in [('tail','head'),('span','head'),('tail','span')]])
        for x,y in pairs:
            z,w=mats[x],mats[y]
            diff=scores[x]-scores[y]
            ci=np.percentile(bootstraps[x]-bootstraps[y],[2.5,97.5],axis=0) if k==10 or x=='latest' and y=='earliest' else np.full((2,2),np.nan)
            da=metrics(z)[:,:,7].mean(1)-metrics(w)[:,:,7].mean(1)
            da=np.round(da,8)
            dt=score(z[drop])-score(w[drop])
            changes.append(dict(**meta,pair=x+'-'+y,**mapping(diff),f1_lo=ci[0,0],f1_hi=ci[1,0],rec_lo=ci[0,1],rec_hi=ci[1,1],
                win=(da>0).sum(),tie=(da==0).sum(),loss=(da<0).sum(),median=np.median(da),mean=da.mean(),
                p10=np.percentile(da,10),p90=np.percentile(da,90),drop10_f1=dt[0],drop10_recall=dt[1],common_f1=score(z[common])[0]-score(w[common])[0]))
        if k==10 and m==20 and model!='C6':
            for pol in ['earliest','latest']:
                qq=ps[(ps.model==model)&(ps.policy==pol)].sort_values('query')
                assert len(qq)==27719 and qq['query'].is_unique
                assert qq.org.nunique()==924 and (qq.org.map(expected)==qq.fold).all()
                direct=f1_score(qq.y,qq.pred,average='macro')*100
                rec=recall_score(qq.y,qq.pred,labels=[2],average=None)[0]*100
                np.testing.assert_allclose([direct,rec],scores[pol][:2],atol=1e-10)
                np.testing.assert_array_equal(confusion_matrix(qq.y,qq.pred).ravel(),mats[pol].sum((0,1)))
                tp=qq.y==2
                for point,pred in [('default',qq.pred==2),('validation80',qq.tp_score>=qq.cutoff)]:
                    op.append(dict(**meta,policy=pol,point=point,queries=len(tp),attacks=tp.sum(),miss=(tp&~pred).sum(),false_escalations=(~tp&pred).sum(),
                                   recall=100*(tp&pred).sum()/tp.sum(),false_per1000=1000*(~tp&pred).mean(),miss_per1000=1000*(tp&~pred).mean()))
    print(v,'verified rows',len(g),len(d),len(ps),len(sel),flush=True)
result=[]; changes=[]; byfold=[]; dg=[]; op=[]
for v in ['snap','full']: calc(v)
for suffix,items in [('metrics',result),('paired',changes),('folds',byfold),('diagnostics',dg),('operating',op)]:
    pd.DataFrame(items).to_csv(A/f'{suffix}.csv',index=False,float_format='%.9f')
b=pd.DataFrame(changes).query('version=="snap" and model=="early" and k==10')
main=b.query('M==20 and pair=="latest-earliest"').iloc[0]
fixed=b.query('M==100 and pair=="tail_random-head_random"').iloc[0]
gate=dict(f1_ge_1=bool(main.f1>=1),ci_lower_positive=bool(main.f1_lo>0),recall_ge_minus1=bool(main.recall>=-1),fixed_positive=bool(fixed.f1>0))
gate['pass']=all(gate.values())
(A/'decision.json').write_text(json.dumps(dict(gate=gate,main=main.to_dict(),fixed=fixed.to_dict()),indent=2))
print(gate)
