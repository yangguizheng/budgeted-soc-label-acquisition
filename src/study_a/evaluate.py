from model import *
def center(a,k=10):
    # Equivalent to squared Euclidean distance on three concatenated one-hot vectors, /2.
    d=(a[:,None,:]!=a[None,:,:]).sum(-1)
    first=d.sum(1).argmin()
    chosen=[first]
    for _ in range(k-1):
        z=d[chosen].min(0);z[chosen]=-1
        chosen.append(np.argmax(z))
    return np.asarray(chosen)
def matched(t):
    n=len(t)
    early=[]; late=[]; pairs=[]
    for key in np.intersect1d(t[:50],t[-50:]):
        s=np.flatnonzero(t[:50]==key); u=np.flatnonzero(t[-50:]==key)+n-50
        pairs.append((-min(len(s),len(u)),key,s,u))
    for neg,key,s,u in sorted(pairs,key=lambda a:(a[0],a[1])):
        take=min(-neg,10-len(early))
        early.extend(s[:take]);late.extend(u[-take:])
        if len(early)==10:
            assert sorted(t[early])==sorted(t[late]) and max(early)<min(late)
            return early,late
    return None
def plan(a,base,m,o):
    n=len(a)
    cover=coverage_order(pd.DataFrame(a,columns=F),np.tile([1,2,3],(n,1)),10)
    s=decisions(a,base,o,m,10,'snap',cover)
    s.append(('kcenter',0,center(a)))
    if m==100:
        alt=matched(a[:,0])
        if alt:
            s.extend([('matched_early',0,alt[0]),('matched_late',0,alt[1])])
    if m in [20,100]:
        for r in range(100):
            z=np.random.default_rng([SEED,91,o,m,r]).permutation(n)
            s.extend([('null_early',r,z[:10]),('null_late',r,z[-10:])])
    return s
def run(v,i):
    tag=v+'_'+str(i)
    x=pd.read_parquet(C/f'{v}.parquet')
    train,voc=load()
    assert not set(x.OrgId)&set(train.OrgId)
    a,y,scale=fields(x,voc)
    b=lgb.Booster(model_file=str(C/f'base{i}.txt'))
    p=b.predict(encode(x,voc),num_threads=4)
    assert np.allclose(p.sum(1),1)
    models={name:lgb.Booster(model_file=str(C/f'{name}{i}.txt')) for name in (ablations if i==0 else ['main'])}
    predlog=[]; rows=[]; diag=[]; chosen=[]
    def record(o,m,k,name,policy,r,truth,pred):
        cm=np.bincount(truth*3+pred,minlength=9)
        rows.append((o,m,k,name,policy,r,*cm))
    def infer(u,mode):
        return models[mode].predict(u.reshape(-1,38)[:,columns(mode)],num_threads=4).reshape(*u.shape[:2],3)
    for m in ([20] if v=='V3' else MS):
        span=10 if v=='V3' else 30
        w=list(windows(x,m,span))
        if not w: continue
        ref=dict(np.load(C/f'ref{m}.npz'))
        nr=neighbor(np.stack([profile(a,h,len(voc['cat'])) for _,h,_,_ in w]),ref)
        for (o,h,allq,_),nbr in zip(w,nr):
            q=allq[:span]
            def feats(qry,idx):
                return features(h,qry,idx,a,y,p,ref['prior'],nbr,scale)
            dec=plan(a[h],p[h],m,o) if i==0 else [('earliest',0,np.arange(10)),('latest',0,np.arange(len(h)-10,len(h)))]
            idx=np.stack([d[2] for d in dec])
            u=feats(q,idx)
            probs=infer(u,'main')
            pred=probs.argmax(-1)
            if i==0:
                c6=match(u)
                record(o,m,0,'base','none',0,y[q],p[q].argmax(-1))
            for j,(pol,r,sel) in enumerate(dec):
                record(o,m,10,'main',pol,r,y[q],pred[j])
                if i==0 and not pol.startswith('null'):
                    record(o,m,10,'C6',pol,r,y[q],c6[j])
                    chosen.append((o,m,pol,r,','.join(map(str,sel)),len(h),len(q)))
            if i: continue
            for name in ['no_title','no_title_det','org_only']:
                pr=infer(u[:2],name).argmax(-1)
                for j,pol in enumerate(['earliest','latest']):
                    record(o,m,10,name,pol,0,y[q],pr[j])
            for k in [5,20]:
                ek=feats(q,np.stack([np.arange(k),np.arange(len(h)-k,len(h))]))
                for name,pr in [('main',infer(ek,'main').argmax(-1)),('C6',match(ek))]:
                    for j,pol in enumerate(['earliest','latest']):
                        record(o,m,k,name,pol,0,y[q],pr[j])
            if m==20 and len(allq)>=90:
                for left,right in [(0,10),(10,30),(30,60),(60,90)]:
                    block=allq[left:right]
                    pr=infer(feats(block,idx[:2]),'main').argmax(-1)
                    for j,pol in enumerate(['earliest','latest']):
                        record(o,m,10,'q'+str(left+1)+'_'+str(right),pol,0,y[block],pr[j])
            truth=y[q]
            hits=u[:2,:,28]>0
            for jj,t in enumerate(q):
                predlog.append((o,m,t,truth[jj],pred[0,jj],pred[1,jj],*probs[0,jj],*probs[1,jj],int(hits[0,jj]),int(hits[1,jj]),len(h)))
            for j in range(2):
                sup=u[j,0,4:7]/10
                tv=.5*np.abs(sup-np.bincount(truth,minlength=3)/len(q)).sum()
                ag=((u[j,:,25:28].argmax(-1)==truth)&hits[j]).sum()
                diag.append((o,m,dec[j][0],len(q),hits[j].sum(),ag,tv,len(allq)))
        print(tag,m,len(w),len(rows),flush=True)
    def save(r,col,n):
        pd.DataFrame(r,columns=col.split()).to_parquet('out/'+tag+'_'+n+'.parquet',index=False)
    save(rows,'org M k model policy draw c0 c1 c2 c3 c4 c5 c6 c7 c8','counts')
    if i==0:
        save(predlog,'org M ix truth early late eb ef et lb lf lt hit_early hit_late n','pred')
        save(diag,'org M policy n_query hit agree tv nq_total','diag')
        save(chosen,'org M policy draw indices n_history n_query','chosen')
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
