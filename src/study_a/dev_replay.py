from base import *
sys.path.insert(0,'../code')
from pilot import coverage_order
from pilot_r2_epita import select_stratified_random,select_fw_dru
O=Path('out')
MS=[20,50,100]
KS=[5,10,20]
I=np.eye(3,dtype=np.float32)
def probs(v,f,folds):
    p=np.full((len(folds),3),np.nan)
    for j in range(5):
        omit=''.join(map(str,sorted({f,j})))
        with np.load(C/f'{v}_{omit}.npz') as b:
            ix=b['idx']
            assert np.array_equal(ix,np.flatnonzero(np.isin(folds,[f,j])))
            keep=folds[ix]==j
            p[ix[keep]]=b['prob'][keep]
    assert np.allclose(p.sum(1),1)
    return p

def draw(t,k,o,r,name):
    rng=np.random.default_rng([20261106,int(o),r])
    n=len(t)
    if name=='random': return rng.permutation(n)[:k]
    if name=='quota': return select_stratified_random(t,k,rng)
    assert name=='balanced'
    p=rng.permutation(n)
    ix=p[np.argsort(t[p],kind='stable')]
    return ix[(np.arange(k)*n+rng.integers(n))//k]

def decisions(a,p,o,m,k,v,cover):
    # Candidate records only. Indices relative to the common decision history.
    n=len(a)
    t,d,c=a.T
    z=np.arange(n)
    res=[('earliest',0,z[:k]),('latest',0,z[-k:]),('spaced',0,((np.arange(k)+.5)*n/k).astype(int))]
    if v=='snap':
        ent=-(p*np.log(np.maximum(1e-12,p))).sum(1)
        res.extend([('entropy',0,np.argsort(-ent,kind='stable')[:k]),('coverage',0,cover[:k]),
                    ('FW_DRU',0,select_fw_dru(t,d,c,p,k))])
    for name in (['random','quota','balanced'] if v=='snap' else ['random','quota']):
        for r in range(10): res.append((name,r,draw(t,k,o,r,name)))
    if m==100:
        for where,ix in [('head',z[:20]),('tail',z[-20:]),('span',((np.arange(20)+.5)*n/20).astype(int))]:
            for name in ['random','quota']:
                for r in range(10): res.append((where+'_'+name,r,ix[draw(t[ix],k,o,r,name)]))
    return res

def features(h,q,idx,keys,y,p,prior,nbr,scale):
    # Episode tensor: selection x query x 38 features, same order as baseline.
    ns,k=idx.shape
    assert idx.min()>=0 and idx.max()<len(h) and (np.diff(np.sort(idx,axis=1),axis=1)>0).all()
    s=h[idx]
    lab=I[y[s]]
    out=np.empty((ns,len(q),38),np.float32)
    out[:,:,:3]=p[q]
    out[:,:,3]=k
    for l,j in enumerate([None,2,1,0]):
        cnt=lab.sum(1)[:,None,:] if j is None else (keys[s,j][:,None,:]==keys[q,j][None,:,None]).astype(np.float32)@lab
        b=4+l*7
        tot=cnt.sum(-1,keepdims=True)
        out[:,:,b:b+3]=cnt
        out[:,:,b+3:b+4]=tot
        out[:,:,b+4:b+7]=(cnt+prior)/(tot+1)
    out[:,:,32:35]=nbr
    out[:,:,35]=keys[q,2]
    out[:,:,36:]=scale[q]
    return out

def match(u):
    pred=u[:,:,4:7].argmax(-1)
    for b in [11,18,25]:
        pred=np.where(u[:,:,b+3]>0,u[:,:,b:b+3].argmax(-1),pred)
    return pred

def run(v,f):
    start=time.time()
    def log(*a): print(v,f,*a,'seconds',round(time.time()-start,1),flush=True)
    X=data(v)
    tag=f'{v}{f}'
    folds=X.fold.to_numpy()
    tr=folds!=f
    pool=sorted(X.loc[tr,'OrgId'].unique())
    valid=set(np.random.default_rng(SEED).choice(pool,len(pool)//10,replace=False))
    p=probs(v,f,folds)
    y=X.y.to_numpy()
    prior=np.bincount(y[tr],minlength=3)/tr.sum()
    X['cat']=pd.Index(sorted(X.loc[tr,'cat'].unique())).get_indexer(X.cat)
    # Training vocabulary only. -1 denotes OOV for LightGBM and the last one-hot bin.
    log('OOV category count',int((X.cat<0).sum()))
    keys=X[['title','det','cat']].to_numpy(dtype='int64')
    scale=X[['n_alerts','n_rows']].to_numpy() if v=='full' else np.ones((len(X),2))
    ent=X.filter(regex='^ent_').to_numpy(dtype=np.float32)
    cats=np.eye(X.cat.max()+1+int(X.cat.min()<0))
    ts=X.ts_first.to_numpy()
    groups=X.groupby('OrgId',sort=True).indices
    windows={}; neighbors={}
    for m in MS:
        profiles=[]; mixes=[]; win={}
        for o,ix in groups.items():
            if len(ix)<m+30: continue
            end=np.searchsorted(ts[ix],ts[ix[m-1]],side='right')
            h,q=ix[:end],ix[end:end+30]
            assert len(q)>0 and ts[h].max()<ts[q].min()
            win[o]=(h,q)
            z=ent[h]
            profiles.append(np.r_[cats[keys[h,2]].mean(0),(z/np.maximum(1,z.sum(1,keepdims=True))).mean(0)])
            if o in pool: mixes.append(np.bincount(y[ix],minlength=3)/len(ix))
        orgs=np.array(list(win))
        assert len(orgs)=={20:924,50:711,100:519}[m]
        train=np.isin(orgs,pool)
        A=np.array(profiles)
        A/=np.linalg.norm(A,axis=1,keepdims=True)
        sim=A@A[train].T
        sim[orgs[:,None]==orgs[train][None,:]]=-np.inf
        top=np.argsort(-sim,axis=1,kind='stable')[:,:20]
        assert not (orgs[train][top]==orgs[:,None]).any()
        neighbors[m]=dict(zip(orgs,np.asarray(mixes)[top].mean(1)))
        windows[m]=win
    def episode(h,q,idx,m,o):
        return features(h,q,idx,keys,y,p,prior,neighbors[m][o],scale)
    training=['early','mixed'] if v=='snap' else ['early']
    Z=[]; T=[]; val=[]; calib=[]; cy=[]
    rng=np.random.default_rng(SEED)
    for m in MS:
        for o,(h,q) in windows[m].items():
            if o not in pool: continue
            for k in KS:
                z=np.arange(len(h))
                ix=[z[:k]]
                if v=='snap':
                    options=[z[:k],z[-k:],draw(keys[h,0],k,o,0,'random'),draw(keys[h,0],k,o,0,'quota'),((np.arange(k)+.5)*len(h)/k).astype(int)]
                    ix.append(options[rng.integers(5)])
                Z.append(episode(h,q,np.stack(ix),m,o))
                T.append(y[q]); val.extend([o in valid]*len(q))
                if o in valid and m==20 and k==10:
                    calib.append(episode(h,q,np.stack([z[:k],z[-k:]]),m,o))
                    cy.extend(y[q])
    Z=np.concatenate(Z,axis=1); T=np.concatenate(T); val=np.array(val)
    calib=np.concatenate(calib,axis=1); cy=np.asarray(cy)
    log('episodes',Z.shape,'validation',val.sum())
    models={}; th={}
    for i,name in enumerate(training):
        d=lgb.Dataset(Z[i,~val],T[~val],categorical_feature=[35])
        va=lgb.Dataset(Z[i,val],T[val],reference=d)
        model=lgb.train(PAR,d,400,valid_sets=[va],callbacks=[lgb.early_stopping(35,verbose=False)])
        model.save_model(str(C/f'{tag}_{name}.txt'))
        models[name]=model
        th[name]={}
        for a,pol in enumerate(['earliest','latest']):
            scores=model.predict(calib[a],num_threads=4)[cy==2,2]
            th[name][pol]=float(np.sort(scores)[int(.2*len(scores))])
        log(name,model.best_iteration,th[name])
    (C/f'{tag}_thresholds.json').write_text(json.dumps(th))
    del Z
    rows=[]; diag=[]; primary=[]; selected=[]
    def process(batch):
        shape=[len(item[3])*len(item[2]) for item in batch]
        mat=np.concatenate([item[4].reshape(-1,38) for item in batch])
        probs_by_model={name:mod.predict(mat,num_threads=4) for name,mod in models.items()}
        offset=0
        for (o,h,q,dec,u,m,k),n in zip(batch,shape):
            num=len(dec)
            truth=y[q]
            tid=I[truth]
            hit=u[:,:,28]>0
            maj=u[:,:,25:28].argmax(-1)
            baseinfo=[(o,f,m,k,pol,r,len(h),len(q),int(len(groups[o])>=130)) for pol,r,_ in dec]
            supports=np.array([idx for _,_,idx in dec])
            votes=u[:,0,4:7]/k
            cand=I[y[h]].mean(0); target=tid.mean(0)
            infos=np.stack([hit.sum(1),((maj==truth)&hit).sum(1),.5*np.abs(votes-cand).sum(1),.5*np.abs(votes-target).sum(1),
                            (len(h)-1-supports).mean(1),np.repeat(.5*np.abs(cand-target).sum(),num)],axis=1)
            diag.extend([a+tuple(b) for a,b in zip(baseinfo,infos)])
            if m==20 and k==10:
                selected.extend([a+(','.join(map(str,s)),) for a,s in zip(baseinfo,supports)])
            def record(name,pr):
                z=pr+truth*3+9*np.arange(num)[:,None]
                cm=np.bincount(z.ravel(),minlength=9*num).reshape(-1,9)
                misses=((pr!=truth)&~hit).sum(1)
                rows.extend([a+(name,)+tuple(b)+(c,) for a,b,c in zip(baseinfo,cm,misses)])
                if m==100 and k==20:
                    for j in range(num-60,num,20):
                        assert (pr[j:j+20]==pr[j]).all()
            if v=='snap': record('C6',match(u))
            for name,b in probs_by_model.items():
                pp=b[offset:offset+n].reshape(num,len(q),3)
                pr=pp.argmax(-1)
                record(name,pr)
                if m==20 and k==10:
                    for j,pol in enumerate(['earliest','latest']):
                        assert dec[j][0]==pol
                        primary.extend([(o,f,name,pol,int(t),int(yt),int(yp),float(sc),th[name][pol]) for t,yt,yp,sc in zip(q,truth,pr[j],pp[j,:,2])])
            offset+=n
        assert offset==len(mat)
    for m in MS:
        batch=[]; size=0
        for o,(h,q) in windows[m].items():
            if o in pool: continue
            assert (folds[h]==f).all() and (folds[q]==f).all()
            cover=coverage_order(pd.DataFrame(keys[h],columns=['title','det','cat']),np.tile([1,2,3],(len(h),1)),20) if v=='snap' else None
            for k in KS if v=='snap' else [10]:
                dec=decisions(keys[h],p[h],o,m,k,v,cover)
                idx=np.stack([t[2] for t in dec])
                u=episode(h,q,idx,m,o)
                batch.append((o,h,q,dec,u,m,k))
                size+=len(dec)*len(q)
                if size>=90000:
                    process(batch); batch=[]; size=0
        if batch: process(batch)
        log('evaluated M',m,'rows',len(rows))
    def save(items,cols,suffix):
        pd.DataFrame.from_records(items,columns=cols).to_parquet(O/f'{tag}_{suffix}.parquet',index=False)
    head='org fold M k policy draw candidates queries common'.split()
    save(rows,head+['model']+[f'c{i}' for i in range(9)]+['unmatched_errors'],'counts')
    save(diag,head+'hits agrees tv_candidate tv_query lag tv_cq'.split(),'diag')
    save(primary,'org fold model policy query y pred tp_score cutoff'.split(),'primary')
    save(selected,head+['indices'],'selection')
    log('done')
if __name__=='__main__': run(sys.argv[1],int(sys.argv[2]))
