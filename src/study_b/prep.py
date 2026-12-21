import sys,json
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,'../study_a_confirm')
from prepare import train,test,dev,lock,keys,cols
from model import data
stats={}
def snap(x,v):
 x=x.copy()
 x['Timestamp']=pd.to_datetime(x.Timestamp,utc=True)
 y=x.groupby(keys).IncidentGrade.agg(['nunique','first'])
 stats[v]=dict(rows=len(x),events=len(y),missing=int((y['nunique']==0).sum()),conflict=int((y['nunique']>1).sum()))
 first=x.sort_values(keys+['Timestamp','AlertId','Id','DetectorId','AlertTitle','Category']).drop_duplicates(keys)
 a=first.drop(columns='IncidentGrade').merge(y.loc[y['nunique']==1,['first']],left_on=keys,right_index=True,validate='1:1')
 a['ts_first']=a.Timestamp.dt.as_unit('s').astype('int64')
 a['y']=a['first'].map({'BenignPositive':0,'FalsePositive':1,'TruePositive':2}).astype(int)
 a=a.rename(columns={'AlertTitle':'title','DetectorId':'det','Category':'cat'})[keys+['ts_first','title','det','cat','y']]
 assert not a.isna().any().any()
 return a
if __name__=='__main__':
 d=data('snap')
 folds=d.drop_duplicates('OrgId').set_index('OrgId').fold
 a=pd.read_parquet(train,columns=cols)
 u=a.loc[~a.OrgId.isin(dev|lock)]
 small=snap(u,'remaining')
 small=small.loc[small.groupby('OrgId').OrgId.transform('size').between(1,29)]
 ids=set(small.OrgId)
 assert not ids & (dev|lock|set(pd.read_parquet('../study_a_confirm/cache/V3.parquet',columns=['OrgId']).OrgId))
 t=pd.concat([b.loc[b.OrgId.isin(dev|ids)] for b in pd.read_csv(test,usecols=cols,chunksize=200000)])
 overlap=pd.MultiIndex.from_frame(t[keys]).isin(pd.MultiIndex.from_frame(a[keys].drop_duplicates()))
 stats['overlap']=len(t.loc[overlap,keys].drop_duplicates())
 t=t[~overlap]
 T=snap(t[t.OrgId.isin(dev)],'T')
 T['fold']=T.OrgId.map(folds).astype(int)
 S=pd.concat([small,snap(t[t.OrgId.isin(ids)],'small_test')])
 S=S[S.groupby('OrgId').OrgId.transform('size')>=30].copy()
 S['fold']=5
 for name,x in [('T',T),('S',S)]:
  assert not x.duplicated(keys).any() and not x.isna().any().any()
  x=x.sort_values(['OrgId','ts_first','IncidentId']).reset_index(drop=True)
  assert not pd.MultiIndex.from_frame(x[keys]).isin(pd.MultiIndex.from_frame(d[keys])).any()
  stats[name+'_used']=dict(orgs=x.OrgId.nunique(),events=len(x))
  x.to_parquet('cache/'+name+'.parquet',index=False)
 print(stats)
 Path('summary/populations.json').write_text(json.dumps(stats,indent=2))
