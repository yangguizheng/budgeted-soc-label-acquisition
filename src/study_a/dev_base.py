import os
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from itertools import combinations
R=Path('../runs/dev_20261106_02')
OLD=Path(os.environ.get("GUIDE_PREPARED_DIR", "data/guide_prepared"))
C=Path('cache')
SEED=20261218
PAR=dict(objective='multiclass',num_class=3,learning_rate=.1,num_leaves=63,min_data_in_leaf=50,feature_fraction=.8,bagging_fraction=.8,bagging_freq=1,max_cat_threshold=64,cat_l2=10,cat_smooth=10,num_threads=4,seed=SEED,verbose=-1,deterministic=True,force_col_wise=True)
def data(ver):
    assert ver in ['snap','full']
    split=json.loads((OLD/'org_split.json').read_text())
    folds=pd.read_csv(R/'folds.csv').query('partition=="A"').set_index('OrgId').fold
    assert len(folds)==folds.index.nunique()==924 and set(folds.index)==set(split['dev']) and not set(split['lock'])&set(folds.index)
    assert np.array_equal(folds.index,np.random.default_rng(20261106).permutation(sorted(folds.index)))
    x=pd.read_parquet(R/'features.parquet').drop(columns='candidate')
    lab=pd.read_parquet(R/'labels.parquet')
    assert x.index.equals(lab.index) and x.index.equals(pd.RangeIndex(len(x))) and len(x)==512338
    assert set(x.OrgId)==set(folds.index) and x.equals(x.sort_values(['OrgId','ts_first','IncidentId']))
    if ver=='full':
        a=pd.read_parquet(OLD/'incidents.parquet',filters=[('OrgId','in',list(split['dev']))])
        x=x[['OrgId','IncidentId','ts_first']].merge(a,on=['OrgId','IncidentId','ts_first'],how='left',validate='1:1',sort=False)
        assert (x.pop('grade')==lab.grade).all()
    x['y']=lab.grade.map(dict(BenignPositive=0,FalsePositive=1,TruePositive=2)).astype(int)
    x['fold']=x.OrgId.map(folds)
    return x
def build(ver,omit):
    t=time.time()
    x=data(ver)
    tr=~x.fold.isin(omit).values
    assert set(x.fold[tr])==set(range(5))-set(omit)
    meta=['OrgId','IncidentId','ts_first','fold','y']
    X=x.drop(columns=meta)
    for col in ['title','det','cat']:
        counts=X.loc[tr,col].value_counts()
        levels=sorted(counts[counts>=(1 if col=='cat' else 10)].index)
        X[col]=pd.Categorical(X[col],categories=levels).codes.astype('int32')
    prefix=C/(ver+'_'+''.join(map(str,omit)))
    print(prefix,'training',tr.sum(),X.shape,flush=True)
    d=lgb.Dataset(X[tr],label=x.y[tr],categorical_feature=['title','det','cat'])
    model=lgb.train(PAR,d,num_boost_round=160)
    model.save_model(str(prefix)+'.txt')
    prob=model.predict(X[~tr],num_threads=4)
    assert np.allclose(prob.sum(1),1)
    np.savez(str(prefix)+'.npz',idx=np.flatnonzero(~tr),prob=prob)
    print(prefix,'done',round(time.time()-t,2),flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:
        for v in ['snap','full']:
            for i in [1,2]:
                for z in combinations(range(5),i): print(v,''.join(map(str,z)))
    else: build(sys.argv[1],list(map(int,sys.argv[2])))
