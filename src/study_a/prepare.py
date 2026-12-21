import os
import json,sys
from pathlib import Path
import pandas as pd, numpy as np
src=Path(os.environ.get("GUIDE_RAW_DIR", "data/guide_raw"))
train=src/'candidates/guide/train.parquet'
test=src/'data/guide/GUIDE_Test.csv'
split=json.load(open('data/guide_prepared/org_split.json'))
dev=set(split['dev']); lock=set(split['lock'])
assert len(dev)==924 and len(lock)==313 and not dev&lock
keys=['OrgId','IncidentId']
cols=keys+['Id','AlertId','Timestamp','DetectorId','AlertTitle','Category','IncidentGrade']
info={}
def prepare(x,v):
    original=len(x)
    x['Timestamp']=pd.to_datetime(x.Timestamp,utc=True)
    y=x.groupby(keys).IncidentGrade.agg(['nunique','first'])
    stats=dict(evidence=original,events=len(y),missing=int((y['nunique']==0).sum()),conflicts=int((y['nunique']>1).sum()))
    first=x.sort_values(keys+['Timestamp','AlertId','Id','DetectorId','AlertTitle','Category']).drop_duplicates(keys)
    a=first.drop(columns='IncidentGrade').merge(y.loc[y['nunique']==1,['first']],left_on=keys,right_index=True,validate='1:1')
    a['ts_first']=a.Timestamp.dt.as_unit('s').astype('int64')
    a['y']=a['first'].map({'BenignPositive':0,'FalsePositive':1,'TruePositive':2}).astype(int)
    a=a.rename(columns={'AlertTitle':'title','DetectorId':'det','Category':'cat'})[keys+['ts_first','title','det','cat','y']]
    assert not a.isna().any().any() and not set(a.OrgId)&dev
    a=a.sort_values(['OrgId','ts_first','IncidentId']).reset_index(drop=True)
    if v=='V3':
        assert not set(a.OrgId)&lock
        a=a.loc[a.groupby('OrgId').OrgId.transform('size').between(30,49)].reset_index(drop=True)
    if v=='V1': assert set(a.OrgId)==lock
    if v=='V2': assert set(a.OrgId)<=lock
    stats.update(orgs=int(a.OrgId.nunique()),used=len(a))
    info[v]=stats
    print(v,stats,flush=True)
    a.to_parquet('cache/'+v+'.parquet',index=False)
if __name__=='__main__' and sys.argv[1]=='guide':
    t=pd.read_parquet(train,columns=cols,filters=[('OrgId','not in',sorted(dev))])
    prepare(t[t.OrgId.isin(lock)],'V1')
    prepare(t[~t.OrgId.isin(lock)],'V3')
    tt=pd.concat([c[c.OrgId.isin(lock)] for c in pd.read_csv(test,usecols=cols,chunksize=200000)],ignore_index=True)
    keep=~pd.MultiIndex.from_frame(tt[keys]).isin(pd.MultiIndex.from_frame(t[keys].drop_duplicates()))
    info['test_train_duplicate_events']=len(tt.loc[~keep,keys].drop_duplicates())
    prepare(tt[keep],'V2')
    json.dump(info,open('summary/populations.json','w'),indent=2)
if __name__=='__main__' and sys.argv[1]=='nad':
    import hashlib
    f=Path('cache/nad.bz2')
    assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()=='ec8738e456f055e48ee99b73e377c4d54e7defa7ed6c7aea7c25f803add52c39'
    a=pd.read_csv(f,usecols=['UNIXtime','SignatureID','Proto','Label'],compression='bz2',engine='pyarrow')
    assert not a.isna().any().any() and set(a.Label)=={0,1}
    a=a.astype('int64').sort_values('UNIXtime',kind='stable').reset_index(drop=True)
    a.to_parquet('cache/nad.parquet',index=False)
    print(a.shape,a.UNIXtime.min(),a.UNIXtime.max())
