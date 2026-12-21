import numpy as np,pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
cm=['c%d'%j for j in range(9)]
def metrics(z):
 c=z.reshape(*z.shape[:-1],3,3)
 y=c.sum(-1);p=c.sum(-2);n=y.sum(-1);tp=c.diagonal(axis1=-2,axis2=-1)
 f1=(200*tp/np.maximum(y+p,1)).mean(-1)
 return np.stack([f1,100*tp[...,2]/np.maximum(y[...,2],1),1000*(y[...,2]-tp[...,2])/n,1000*(p[...,2]-tp[...,2])/n,100*z[...,0]*0+100*tp.sum(-1)/n],-1)
pairs=[];scores=[]
for v in ['T','V1','V2']:
 d=pd.concat([pd.read_parquet(i) for i in sorted(Path('out').glob('post_'+v+'?.parquet'))])
 for mode,g in [('fixed',d.query('scenario=="fixed"')),('all',d.query('scenario=="roll"')),('last',d.query('scenario=="roll" and M==100'))]:
  n=g.org.nunique()
  w=np.random.default_rng(20261219).multinomial(n,[1/n]*n,5000).astype(float)
  estimates={};bs={};mats={}
  for pol,s in g.groupby('policy'):
   a=s.groupby(['org','draw'])[cm+['hit']].sum().values.reshape(n,-1,10)
   z=a[:,:,:9];mats[pol]=z
   m=metrics(z.sum(0));estimates[pol]=m.mean(0)
   bs[pol]=metrics((w@z.reshape(n,-1)).reshape(5000,-1,9)).mean(1)
   scores.append([v,mode,pol,n,z[:,0].sum(),*m.mean(0),100*a[:,:,-1].sum()/z.sum()])
   if mode=='fixed' and pol=='quota' and v in ['V1','V2']:
    t=pd.read_csv('../study_a_confirm/summary/metrics.csv').query('cohort==@v and M==100 and k==10 and model=="main" and policy=="quota"').iloc[0]
    np.testing.assert_allclose(m[:,0].mean(),t.f1,atol=1e-7)
    print('R4',v,'quota PASS',t.f1)
  for l,r in [('P','quota'),('P','Q'),('P','C'),('P','F'),('Q','quota'),('C','quota'),('C','Q'),('R','quota'),('Q','R'),('P','PR'),('P','R')]:
   if l not in mats or r not in mats:continue
   dif=estimates[l]-estimates[r];b=bs[l]-bs[r]
   pairs.append([v,mode,l+'-'+r,*dif,*np.percentile(b[:,0],[2.5,97.5]),*np.percentile(b[:,1],[2.5,97.5])])
  if v=='T' and mode=='fixed':
   y,p=np.indices((3,3))
   for pol,z in mats.items():
    for i,count in enumerate(z.sum(0)):
     x=f1_score(y.ravel(),p.ravel(),sample_weight=count,average='macro')*100
     assert abs(x-metrics(count)[0])<1e-10
   a=mats['P'];b=mats['quota']
   draws=metrics(a.sum(0))[0]-metrics(b.sum(0))
   pd.DataFrame(draws,columns='f1 recall miss false accuracy'.split()).to_csv('summary/per_draw.csv',index=False)
   rng=np.random.default_rng(20261219);samples=[]
   for _ in range(20):
    wt=rng.multinomial(n,[1/n]*n,5000).astype(float)
    samples.append(metrics(wt@a[:,0,:])[:,0]-metrics((wt@b.reshape(n,90)).reshape(5000,10,9))[:,:,0].mean(1))
   out=[]
   for k in [1,4,20]:
    q=np.concatenate(samples[:k]);lo,hi=np.percentile(q,[2.5,97.5])
    out.append([len(q),q.mean(),lo,hi])
   print('bootstrap',out)
   pd.DataFrame(out,columns='reps mean lo hi'.split()).to_csv('summary/resamples.csv',index=False)
pd.DataFrame(pairs,columns='cohort stage pair f1 recall miss false accuracy lo hi rec_lo rec_hi'.split()).to_csv('summary/post_pairs.csv',index=False)
pd.DataFrame(scores,columns='cohort stage policy orgs queries f1 recall miss false accuracy hit'.split()).to_csv('summary/post_metrics.csv',index=False)
print('POST PASS')
