from audit import exact
import replicate as mod
import sys
from pathlib import Path
import numpy as np,pandas as pd
old=mod.adjust
def use(b,pol,k,prev=(),r=0):
 if pol=='IQ':return exact(b,k,prev)
 return old(b,pol,k,prev,r)
mod.adjust=use
if len(sys.argv)>1:
 src=Path('replicate.py').read_text()
 src=src[src.index('def run('):src.index("if __name__")].replace("policies=['P','F','Q','quota','C']+(['R','PR'] if mode=='fixed' else [])","policies=['IQ']").replace("out/post_","out/integer_")
 src=src[:src.index(' if f<5:\n  old=')]
 exec(src,vars(mod))
 mod.run('T',int(sys.argv[1]))
else:
 a=pd.concat([pd.read_parquet(f'out/integer_T{i}.parquet') for i in range(5)])
 h=pd.concat([pd.read_parquet(f'out/post_T{i}.parquet') for i in range(5)])
 raw=pd.concat([a,h[h.policy.isin(['P','Q','C'])]])
 rows=[]
 def compute(c):
  m=c.reshape(-1,3,3);r=m.sum(-1);p=m.sum(-2)
  return (200*m.diagonal(axis1=1,axis2=2)/np.maximum(1,r+p)).mean(1)
 for stage,u in [('fixed',raw[raw.scenario=='fixed']),('all',raw[raw.scenario=='roll']),('last',raw[(raw.scenario=='roll')&(raw.M==100)])]:
  mats={k:g.groupby('org')[mod.cm].sum().to_numpy() for k,g in u.groupby('policy')}
  n=len(mats['P']);w=np.random.default_rng(20261219).multinomial(n,[1/n]*n,5000)
  for v in ['P','C','Q']:
   z=mats['IQ'];d=mats[v]
   if stage=='fixed' and v=='C':assert (d==z).all()
   scores=compute(w@d)-compute(w@z)
   aa=compute(d.sum(0))[0];bb=compute(z.sum(0))[0]
   rows.append([stage,v+'-IQ',aa,bb,aa-bb,*np.percentile(scores,[2.5,97.5])])
 pd.DataFrame(rows,columns='stage pair left right f1 lo hi'.split()).to_csv('summary/quota_ties.csv',index=False)
