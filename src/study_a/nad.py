"""External binary transport test with no training, independent of GUIDE."""
from model import *
def run(m):
    df=pd.read_parquet(C/'nad.parquet')
    ts=df.UNIXtime.to_numpy()
    sig=df.SignatureID.to_numpy(); proto=df.Proto.to_numpy(); y=df.Label.to_numpy()
    start=ts[0]//86400
    offsets=np.r_[0,np.flatnonzero(np.diff(ts//3600))+1,len(df)]
    cm={}; counts={}; hours=0
    for left,right in zip(offsets[:-1],offsets[1:]):
        if right-left<m+30: continue
        end=np.searchsorted(ts,ts[left+m-1],side='right')
        if end>=right: continue
        assert ts[end]>ts[end-1]
        hr=int(ts[left]//3600)
        week=int((ts[left]//86400-start)//7)
        hours+=1
        h=np.arange(left,end); n=len(h)
        q=np.arange(end,min(end+30,right))
        sel={'earliest':h[:10][None,:],'latest':h[-10:][None,:],
             'spaced':h[((np.arange(10)+.5)*n/10).astype(int)][None,:]}
        pools={'':h}
        if m==100: pools.update(head_=h[:20],tail_=h[-20:])
        for key,pool in pools.items():
            for name in ('random','quota'):
                sel[key+name]=np.stack([pool[draw(sig[pool],10,hr,r,name)] for r in range(10)])
        idx=np.vstack(list(sel.values()))
        assert (np.diff(np.sort(idx,axis=1),axis=1)>0).all() and idx.max()<q.min()
        lab=y[idx]*2-1
        pred=np.broadcast_to(lab.sum(1)[:,None]>0,(len(lab),len(q))).copy()
        for feature in (proto,sig):
            same=feature[idx][:,None,:]==feature[q][None,:,None]
            pred=np.where(same.any(-1),(same*lab[:,None,:]).sum(-1)>0,pred)
        z=pred+2*y[q]+4*np.arange(len(idx))[:,None]
        mat=np.bincount(z.ravel(),minlength=len(idx)*4).reshape(-1,4)
        cm[week]=cm.get(week,0)+mat
        counts[week]=counts.get(week,0)+1
    rows=[]
    for week,mat in cm.items():
        i=0
        for name,s in sel.items():
            for r in range(len(s)):
                rows.append((week,m,name,r,counts[week],*mat[i]));i+=1
    pd.DataFrame(rows,columns=['org','M','policy','draw','hours','c0','c1','c2','c3']).to_parquet(f'out/nad{m}.parquet',index=False)
    print('NAD',m,len(cm),hours,len(df),flush=True)
if __name__=='__main__': run(int(sys.argv[1]))
