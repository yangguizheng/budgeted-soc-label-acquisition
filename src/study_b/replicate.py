from policy import *
from pilot_r2_epita import build_epita_features_for_support
from collections import Counter
cm=['c%d'%i for i in range(9)]
def adjust(b,policy,k,prev=(),r=0):
 if policy=='C':
  z=list(prev)
  while len(z)<k:
   cnt=np.bincount(b.g[z],minlength=b.d)
   delta=k*b.c-cnt*b.n
   delta[cnt==b.c]=-100000
   j=b.priority[delta[b.priority].argmax()]
   ix=next(i for i in range(b.n-1,-1,-1) if b.g[i]==j and i not in z)
   z.append(ix)
  return np.array(z)
 if policy in ('PR','R'):
  old=b.choose('quota' if policy=='R' else 'P',k,r)
  rng=np.random.default_rng([20261219,b.o,r,73])
  z=[]
  for j,c in sorted(Counter(b.g[old]).items()):
   cand=np.flatnonzero(b.g==j)
   z.extend(cand[-c:] if policy=='R' else rng.choice(cand,c,replace=False))
  z=np.array(z)
  assert np.array_equal(np.sort(b.t[old]),np.sort(b.t[z]))
  return z
 return b.choose(policy,k,r,prev)
def run(v,f):
 d=data('snap')
 train=d[d.fold!=f].reset_index(drop=True)
 x=(pd.read_parquet('cache/T.parquet').query('fold==@f') if f<5 else pd.read_parquet(R4/(v+'.parquet'))).reset_index(drop=True)
 assert set(train.OrgId).isdisjoint(x.OrgId)
 prior=np.bincount(train.y)/len(train)
 enc={}
 for c in F:
  n=train[c].value_counts()
  levels=sorted(n[n>=(1 if c=='cat' else 10)].index)
  enc[c]=pd.Categorical(x[c],categories=levels).codes.astype('int32')
 train['cat_code']=pd.Categorical(train.cat,categories=levels).codes
 x['cat_code']=enc['cat']
 x['n_alerts']=x['n_rows']=1
 ncat=len(levels)+int(f==5 or x.cat_code.min()<0)
 net=lgb.Booster(model_file=str(R3/f'snap{f}_early.txt' if f<5 else R4/'main0.txt'))
 base=lgb.Booster(model_file=str(R3/f'snap_{f}.txt' if f<5 else R4/'base0.txt'))
 pp=base.predict(pd.DataFrame(enc),num_threads=1)
 rec=lgb.Booster(model_file=f'cache/rec{f}.txt')
 def cut(df,m):
  z=df.groupby('OrgId').cumcount()
  return df.OrgId.map(df.loc[z==m-1].set_index('OrgId').ts_first)
 def head(df,m):return df[df.ts_first<=cut(df,m)]
 def vec(df):
  t=pd.crosstab(df.OrgId,df.cat_code).reindex(columns=list(range(len(levels)))+[-1]*(ncat-len(levels)),fill_value=0)
  return t.index,t.to_numpy()/t.sum(axis=1).values[:,None]
 Y=x[x.groupby('OrgId').OrgId.transform('size')>=130]
 Y=Y[Y.ts_first.groupby(Y.OrgId).transform('max')>cut(Y,100)]
 result=[]
 for mode,rank,k in [('fixed',100,10),('roll',50,4),('roll',75,7),('roll',100,10)]:
  if rank==50:prior_ix={}
  m=50 if rank==75 else rank
  tr=train[train.groupby('OrgId').OrgId.transform('size')>=m+30]
  test=x[x.groupby('OrgId').OrgId.transform('size')>=m+30]
  hi=head(Y,rank)
  q=Y[Y.ts_first>cut(Y,rank)]
  q=q.groupby('OrgId').head(30) if rank==100 else q[q.ts_first<=cut(Y,rank+25).loc[q.index]]
  ai,A=vec(head(tr,m));bi,B=vec(head(test,rank))
  if f==5:
   A=np.stack([a/np.linalg.norm(a) for a in A])
   B=np.stack([a/np.linalg.norm(a) for a in B])
  else:
   A=A/np.linalg.norm(A,axis=1,keepdims=True);B=B/np.linalg.norm(B,axis=1,keepdims=True)
  sim=B@A.T if rank!=75 or f==5 else np.stack([b@A.T for b in B])
  mix=pd.crosstab(tr.OrgId,tr.y,normalize='index').loc[ai].values
  nbr=dict(zip(bi,mix[np.argsort(-sim,axis=1,kind='stable')[:,:20]].mean(1)))
  policies=['P','F','Q','quota','C']+(['R','PR'] if mode=='fixed' else [])
  cases=[(pol,r) for pol in policies for r in range(10 if pol in ('quota','R','PR') else 1)]
  selects={z:[] for z in cases}
  for o,h in hi.groupby('OrgId'):
   b=Batch(h[['title','det','cat_code']].to_numpy(),o,rec)
   for pol,r in cases:
    prev=() if mode=='fixed' else prior_ix.get((o,pol,r),())
    zz=adjust(b,pol,k,prev,r)
    if mode=='roll':prior_ix[o,pol,r]=zz
    assert len(set(zz))==k and min(zz)>=0 and max(zz)<len(h)
    selects[pol,r].extend(h.index[zz])
  for (pol,r),sel in selects.items():
   Z=build_epita_features_for_support(x.loc[sel],q,pp[q.index],nbr,prior,k)
   pred=net.predict(Z,num_threads=1).argmax(1)
   w=pd.DataFrame({'org':q.OrgId.values,'i':3*q.y.values+pred,'hit':(Z[:,28]>0).astype(int)})
   a=pd.crosstab(w.org,w.i).reindex(columns=range(9),fill_value=0)
   a.columns=cm;a['hit']=w.groupby('org').hit.sum()
   result.append(a.reset_index().assign(scenario=mode,M=rank,k=k,policy=pol,draw=r))
 u=pd.concat(result,ignore_index=True)
 u.to_parquet('out/post_'+v+str(f)+'.parquet',index=False)
 if f<5:
  old=pd.read_parquet(f'out/T{f}.parquet')
  cols=['org','scenario','M','k','policy','draw']
  old=old.query('model=="early" and ((scenario=="fixed" and M==100 and k==10) or scenario=="roll") and policy in ["P","F","Q","quota"]')
  pre=old.set_index(cols)[cm+['hit']].sort_index()
  post=u[u.policy.isin(['P','F','Q','quota'])].set_index(cols)[cm+['hit']].sort_index()
  assert pre.index.equals(post.index)
  for (s,rank),z in pre.groupby(['scenario','M']):
   diff=(z!=post.loc[z.index]).any(axis=1)
   print(v,f,s,rank,len(z),diff.sum(),flush=True)
  assert pre.equals(post) or (pre.values==post.values).all()
 print('PASS',v,f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
