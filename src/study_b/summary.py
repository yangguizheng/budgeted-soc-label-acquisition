from pathlib import Path
import numpy as np,pandas as pd,sys,json
from functools import lru_cache
V=sys.argv[1]
nc=2 if V=='N' else 3
cm=['c'+str(j) for j in range(nc**2)]
cols=cm+['hit']
names=['f1','recall','accuracy','miss','false','hit','cost1','cost5','cost10','precision']
scores=[];pairs=[];adjusted=[];interaction=[];folds=[];roster=[]
def met(z):
 c=z[...,:-1].reshape(*z.shape[:-1],nc,nc)
 tp=c.diagonal(axis1=-2,axis2=-1)
 t=c.sum(-1);p=c.sum(-2);n=t.sum(-1)
 f1=(200*tp/np.maximum(1,t+p)).mean(-1)
 recall=100*tp[...,-1]/np.maximum(1,t[...,-1])
 precision=100*tp[...,-1]/np.maximum(1,p[...,-1])
 miss=1000*(t[...,-1]-tp[...,-1])/n;false=1000*(p[...,-1]-tp[...,-1])/n
 return np.stack([f1,recall,100*tp.sum(-1)/n,miss,false,100*z[...,-1]/n,miss+false,5*miss+false,10*miss+false,precision],-1)
def arr(h):
 y=h.groupby(['unit','draw'])[cols].sum().reset_index().sort_values(['unit','draw'])
 n=y.unit.nunique();d=y.draw.nunique();assert len(y)==n*d
 return y[cols].to_numpy().reshape(n,d,len(cols))
@lru_cache(4)
def W(n,R,seed):
 return np.random.default_rng(seed).multinomial(n,np.ones(n)/n,R).astype(float)
def boot(x,R=5000,seed=20261219):
 n,d,c=x.shape
 return met((W(n,R,seed)@x.reshape(n,d*c)).reshape(R,d,c)).mean(1)
def grp(h,sc,m,k,model,subset='all',special=None,seed=20261219):
 if not len(h):return {}
 tag=dict(cohort=V,scenario=sc,M=m,k=k,model=model,subset=subset,episodes=h.org.nunique(),units=h.unit.nunique())
 mats={};ests={};bs={};ref=None
 for pol,d in h.groupby('policy'):
  z=arr(d);mats[pol]=z
  targets=z[...,:-1].reshape(*z.shape[:-1],nc,nc).sum(-1)
  if ref is None:ref=targets[:,0]
  assert np.all(targets==ref[:,None,:])
  vals=met(z.sum(0))
  ests[pol]=vals.mean(0)
  tag.update(queries=int(ref.sum()),positives=int(ref[:,-1].sum()))
  scores.append(dict(**tag,policy=pol,draws=z.shape[1],f1sd=vals[:,0].std(),distinct=d.distinct.mean(),**dict(zip(names,ests[pol]))))
 primary=(V=='T' and sc=='fixed' and m==100 and k==10 and model=='early' and subset=='all')
 if special is None:
  tests=[('P',p) for p in mats if p!='P']+[('G',p) for p in ['quota','latest','Q','random','P','F','balanced'] if p in mats]+[('Q','quota'),('F','quota'),('Q','latest'),('F','Q')]
  if 'B' in mats:tests.extend([('B','P'),('B','quota')])
 else:tests=special
 results={}
 for l,r in tests:
  if l not in mats or r not in mats:continue
  for key in [l,r]:
   if key not in bs:bs[key]=boot(mats[key],seed=seed)
  diff=ests[l]-ests[r];b=bs[l]-bs[r]
  bounds=np.percentile(b,[2.5,97.5],axis=0)
  ac=np.round(met(mats[l])[...,2].mean(1)-met(mats[r])[...,2].mean(1),9)
  rec=dict(**tag,pair=l+'-'+r,win=(ac>0).sum(),tie=(ac==0).sum(),loss=(ac<0).sum(),**dict(zip(names,diff)))
  rec.update({a+s:bounds[j,i] for i,a in enumerate(names) for j,s in enumerate(['_lo','_hi'])})
  pairs.append(rec)
  if l=='P' and r=='quota':results['primary']=(diff,b)
 if primary:
  zz=boot(mats['P'],20000)[:,0]
  for pol in ['quota','latest','spaced','random','balanced','center','coverage','Q']:
   b=zz-boot(mats[pol],20000)[:,0]
   lo,hi=np.percentile(b,[2.5/8,100-2.5/8])
   adjusted.append(dict(pair='P-'+pol,f1=ests['P'][0]-ests[pol][0],lo=lo,hi=hi))
 return results
g=pd.concat([pd.read_parquet(i) for i in sorted(Path('out').glob(V+'[0-5].parquet'))],ignore_index=True)
assert not g.duplicated(['scenario','org','model','M','k','policy','draw']).any()
assert np.array_equal(g[cm].sum(1),g.queries)
for key,h in g.groupby(['scenario','M','k','model']):
 grp(h,*key)
 if key[0]=='fixed' and key[2]==10 and key[3] in ('early','nad'):
  base=h[h.policy.isin(['G','P','Q','F','latest','quota','random','balanced'])]
  for i,(label,flag) in enumerate([('many',base.types>10),('shift',base.tv>=.5)]):
   ab=[]
   for val in [False,True]:
    sub=grp(base[flag==val],*key,subset=label+str(int(val)),seed=20261219+int(val))
    if 'primary' in sub:ab.append(sub['primary'])
   if len(ab)==2 and V!='N':
    z=ab[1][0]-ab[0][0];b=ab[1][1]-ab[0][1];lo,hi=np.percentile(b[:,0],[2.5,97.5])
    interaction.append(dict(cohort=V,M=key[1],split=label,difference=z[0],lo=lo,hi=hi))
  for (many,shift),s in base.groupby([base.types>10,base.tv>=.5]):
   grp(s,*key,subset='cell%d%d'%(many,shift))
  for rule,a in h[h.policy=='G'].groupby('route'):
   roster.append(dict(cohort=V,M=key[1],route=rule,episodes=len(a),queries=a.queries.sum()))
  for f,u in base.groupby('fold'):
   for pol,a in u.groupby('policy'):
    z=arr(a);est=met(z.sum(0)).mean(0)
    folds.append(dict(cohort=V,M=key[1],fold=f,policy=pol,n=u.org.nunique(),f1=est[0],recall=est[1]))
if V=='T':
 sub=g[(g.model=='early')&(g.M==100)&(g.k==10)]
 pols=['P','G','Q','F','quota','random','latest','spaced','B']
 def compare(h,sc,tests):
  h=h.copy();h['policy']=h.scenario+'_'+h.policy
  grp(h,sc,100,10,'early',special=tests)
 compare(sub[sub.scenario.isin(['fixed','front','roll'])],'last_stage',[(a+'_'+p,b+'_'+p) for p in pols for a,b in [('roll','front'),('roll','fixed'),('fixed','front')]]+[('roll_B','fixed_P')])
 compare(sub[sub.scenario.isin(['fixed','delay5','delay15'])],'latency',[(a+'_'+p,'fixed_'+p) for p in pols for a in ['delay5','delay15']])
 h=g[g.scenario.isin(['front','roll'])].copy()
 h['policy']=h.scenario+'_'+h.policy
 grp(h,'all_stages',0,10,'early',special=[('roll_'+p,'front_'+p) for p in pols]+[('roll_P','roll_quota'),('roll_B','roll_P'),('roll_P','front_quota'),('roll_G','roll_P'),('roll_P','roll_latest'),('roll_P','roll_Q')])
 for n,v in [('adjusted',adjusted)]:
  pd.DataFrame(v).to_csv('summary/'+n+'.csv',index=False)
for name,z in [('metrics',scores),('pairs',pairs),('interaction',interaction),('folds',folds),('routes',roster)]:
 if z:pd.DataFrame(z).to_csv('summary/'+V+'_'+name+'.csv',index=False,float_format='%.9f')
if V=='T':
 a=[z for z in pairs if z['scenario']=='fixed' and z['subset']=='all' and z['model']=='early' and z['M']==100 and z['k']==10 and z['pair']=='P-quota'][0]
 verdict=bool(a['f1']>=1 and a['f1_lo']>0 and a['recall']>=-1)
 with open('summary/decision.json','w') as f:json.dump(dict(passed=verdict,primary=a),f,default=int,indent=2)
print(V,len(scores),len(pairs))
