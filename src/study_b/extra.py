import pandas as pd, numpy as np
from pathlib import Path
rows=[]
t=pd.concat([pd.read_parquet(p) for p in Path('out').glob('T?.parquet')]).query('scenario=="roll"')
n=t.org.nunique()
w=np.random.default_rng(20261219).multinomial(n,[1/n]*n,5000).astype(float)
def score(p):
 z=t[t.policy==p].groupby(['org','draw'])[['c'+str(j) for j in range(9)]].sum().values.reshape(n,-1)
 c=(np.vstack([np.ones(n),w])@z).reshape(5001,-1,3,3)
 return (200*c.diagonal(axis1=-2,axis2=-1)/np.maximum(1,c.sum(-1)+c.sum(-2))).mean((1,2))
for p in ['random','spaced','quota']:
 z=score('P')-score(p)
 rows.append(['roll_P-roll_'+p,z[0],*np.percentile(z[1:],[2.5,97.5])])
pd.DataFrame(rows,columns='pair f1 lo hi'.split()).to_csv('summary/extra.csv',index=False)
