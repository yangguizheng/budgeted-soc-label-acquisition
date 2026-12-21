"""Exploratory paired contrast of position effects on the same organizations."""
import pandas as pd,numpy as np
cm=['c'+str(j) for j in range(9)]
rows=[]
for v in ['V1','V2','V3']:
    a=pd.read_parquet('out/'+v+'_0_counts.parquet').query('k==10')
    for m,d in a.groupby('M'):
        def select(model,p):
            return d[(d['model']==model)&(d.policy==p)].set_index('org')[cm].sort_index()
        for control in ['no_title','no_title_det','org_only','matched']:
            if control=='matched' and m!=100:continue
            x,y=(select('main','matched_late'),select('main','matched_early')) if control=='matched' else (select(control,'latest'),select(control,'earliest'))
            org=x.index; n=len(x)
            assert y.index.equals(org)
            w=np.random.default_rng(20261218).multinomial(n,np.ones(n)/n,2000)
            weights=np.vstack([np.ones(n),w])
            def f(z):
                a=(weights@z.loc[org].values).reshape(-1,3,3)
                return (200*a.diagonal(axis1=1,axis2=2)/np.maximum(1,a.sum(1)+a.sum(2))).mean(1)
            main=f(select('main','latest'))-f(select('main','earliest'))
            alt=f(x)-f(y)
            delta=main-alt
            lo,hi=np.percentile(delta[1:],[2.5,97.5])
            rows.append((v,m,control,n,main[0],alt[0],delta[0],lo,hi))
z=pd.DataFrame(rows,columns='cohort M control orgs main alt attenuation lo hi'.split())
z.to_csv('summary/posthoc_attenuation.csv',index=False)
print(z.round(2).to_string(index=False))
