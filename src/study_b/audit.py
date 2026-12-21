"""Post-unblinding index, timing, external vote and quota tie checks."""
from policy import *
from collections import Counter
import json
def exact(b,k,old=()):
 available=np.ones(b.n,bool);available[list(old)]=False
 n=int(available.sum()); c=np.bincount(b.g[available],minlength=b.d)
 need=k-len(old);z=list(old)
 slots=(need*c)//n;remainder=need*c%n
 order=np.lexsort((-b.last,-remainder));slots[order[:need-slots.sum()]]+=1
 for j in np.flatnonzero(slots):
  z.extend(np.flatnonzero(available&(b.g==j))[-slots[j]:])
 return np.asarray(z,int)
def audit_guide(v):
 recs=0;sets=0;diff=0;delta=0;plateau=0;small=0;tot=0;nseq=0
 x=data('snap') if v=='D' else pd.read_parquet('cache/'+v+'.parquet')
 for f in ([5] if v=='S' else range(5)):
  d=x[x.fold==f];ts=d.ts_first.to_numpy();a=d[F].to_numpy()
  sel=pd.read_parquet(f'out/{v}{f}_choices.parquet')
  net=lgb.Booster(model_file='cache/rec%d.txt'%f)
  z={int(o):ix for o,ix in d.groupby('OrgId').indices.items()}
  for (o,s,m,k),g in sel.groupby(['org','scenario','M','k']):
   t=ts[z[o]];n=np.searchsorted(t,t[m-1],side='right')
   rank=m-int(s[5:]) if s.startswith('delay') else m
   cap=np.searchsorted(t,t[rank-1],side='right')
   idx=np.stack(g.indices.to_numpy())
   assert cap<=n and t[n]>t[n-1] and idx.min()>=0 and idx.max()<cap and idx.shape[1]==k
   assert (np.diff(np.sort(idx,axis=1),axis=1)>0).all()
   recs+=len(g)
   if v!='T' or s!='fixed' or m!=100 or k!=10:continue
   batch=Batch(a[z[o][:n]],o,net)
   policies=g[g.draw==0].set_index('policy').indices
   assert np.array_equal(policies.G,policies[batch.gate(k)])
   sets+=1
   diff+=int(set(policies.P)!=set(policies.L))
   delta+=int(set(policies.Q)!=set(exact(batch,10)))
   plateau+=int(len(set(batch.t))<=10 and batch.tv>=0.5)
   small+=int(cap>100)
  if v=='T':
   for (o,pol,r),u in sel[sel.scenario=='roll'].groupby(['org','policy','draw']):
    old=[]
    for row in u.sort_values('M').itertuples():
     assert set(old)<=set(row.indices)
     old=row.indices
    assert len(old)==10
    nseq+=1
   for (o,pol,r),u in sel[sel.scenario=='front'].groupby(['org','policy','draw']):
    assert all(set(ii)==set(u.indices.iloc[0]) for ii in u.indices)
   for o in sel.loc[sel.scenario=='roll','org'].unique():
    t=ts[z[o]]
    a1,b1,c1=np.searchsorted(t,t[[49,74,99]],side='right')
    tot+=min(len(t),c1+30)-a1
 print(v,'checked supports',recs,'T main organizations',sets,'P L differences',diff,'Q exact differences',delta,'large change / few titles',plateau,'expanded cutoff',small,'staged windows',tot,'sequences',nseq,flush=True)
def nad():
 a=pd.read_parquet('cache/groups.parquet');t=a.UNIXtime.to_numpy()
 orig=pd.read_parquet(R4/'nad.parquet',columns=['UNIXtime']).UNIXtime.to_numpy()
 b=pd.read_parquet('cache/extra.parquet')
 assert b.hr.is_unique and b.week.nunique()==79
 sel=pd.concat([pd.read_parquet(f'out/N{j}_choices.parquet') for j in range(6)])
 raw=pd.concat([pd.read_parquet(f'out/N{j}.parquet') for j in range(6)])
 ix=sel.query('policy=="P"').set_index('org').indices
 sig=a.SignatureID.to_numpy();pr=a.Proto.to_numpy();y=a.Label.to_numpy()
 s=0;cms=[]
 for w in b.itertuples():
  assert orig[w.end+29]<orig[w.new] and orig[w.mid-1]<orig[w.mid] and orig[w.stop-1]//3600==w.hr
  end=s+w.mid-w.new;stop=s+w.stop-w.new
  assert np.array_equal(t[s:stop],orig[w.new:w.stop])
  sup=s+ix.loc[w.hr];assert sup.max()<end and len(set(sup))==10
  cm=np.zeros(4,int)
  def vote(col):
   stats={}
   for j in sup:stats[col[j]]=stats.get(col[j],0)+2*y[j]-1
   return {k:int(v>0) for k,v in stats.items()}
  aa=vote(sig);bb=vote(pr);d=int(y[sup].sum()>5)
  for j in range(end,stop):
   cm[2*y[j]+aa.get(sig[j],bb.get(pr[j],d))]+=1
  cms.append(cm)
  s=stop
 assert s==len(y)
 assert np.array_equal(np.stack(cms),raw.query('policy=="P"').sort_values('org')[['c0','c1','c2','c3']].to_numpy())
 idx=np.stack(sel.indices.values)
 assert np.all(np.diff(np.sort(idx,axis=1),axis=1)>0) and idx.min()>=0 and np.all(idx.max(1)<sel.org.map(b.set_index('hr').eval('mid-new')).to_numpy())
 print('N all supports',len(sel),'checked P votes',np.sum(cms),'extra hours',len(b),'no temporal overlap')
if __name__=='__main__':
 for v in 'TSD':audit_guide(v)
 nad()
 print('PASS')
