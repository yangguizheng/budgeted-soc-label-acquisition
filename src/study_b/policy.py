import numpy as np,pandas as pd,lightgbm as lgb,sys
from pathlib import Path
sys.path.insert(0,'../study_a_confirm')
from model import windows,draw,coverage_order,data,features,F,MS
from evaluate import center
R3=Path('../study_a_dev/cache')
R4=Path('../study_a_confirm/cache')
def stats(t):
 n=len(t);levels,g,c=np.unique(t,return_inverse=True,return_counts=True)
 d=len(c)
 def rate(part):return np.bincount(part,minlength=d)/len(part)
 first=np.full(d,n);last=np.zeros(d,int)
 np.minimum.at(first,g,np.arange(n));np.maximum.at(last,g,np.arange(n))
 half=rate(g[n//2:]);tv=.5*np.abs(half-rate(g[:n//2])).sum()
 z=np.column_stack([np.full(d,n),c,c/n,rate(g[-5:]),rate(g[-10:]),rate(g[-20:]),half,first/n,last/n,
      (last-first)/np.maximum(c-1,1),np.full(d,d),np.full(d,c.max()/n),np.full(d,tv)])
 return levels,g,c,z,tv,last
def train(f):
 x=data('snap');x=x.loc[x.fold!=f].reset_index(drop=True)
 t=x.title.to_numpy();xx=[];yy=[]
 for m in MS:
  for o,h,q,_ in windows(x,m):
   level,g,c,z,_,_=stats(t[h])
   xx.append(z);yy.append((level[:,None]==t[q[:30]][None,:]).mean(1))
 X=np.vstack(xx);Y=np.concatenate(yy)
 b=lgb.train(dict(objective='poisson',num_leaves=15,learning_rate=.06,min_data_in_leaf=60,seed=20261219,
   deterministic=True,force_col_wise=True,num_threads=1,verbosity=-1),lgb.Dataset(X,label=Y),num_boost_round=80)
 b.save_model('cache/rec%d.txt'%f)
 print('fold',f,'training organizations',x.OrgId.nunique(),'rows',len(X),flush=True)
class Batch:
 def __init__(self,a,o,model):
  self.a=a;self.o=o;self.t=a[:,0];self.n=len(a)
  lev,self.g,self.c,z,self.tv,self.last=stats(self.t)
  self.d=len(self.c)
  v=model.predict(z,num_threads=1)
  self.w=.8*v/v.sum()+.2*self.c/self.n
  self.priority=np.argsort(-self.last)
  self.freq=self.c/self.n
 def gate(self,k):
  return 'P' if self.d>k else ('latest' if self.tv>=.5 else 'Q')
 def choose(self,rule,k,r=0,prev=(),grades=()):
  prev=list(prev);n=self.n;c=self.c;g=self.g
  cnt=np.bincount(g[prev],minlength=self.d)
  avail=np.ones(n,bool);avail[prev]=False
  left=np.flatnonzero(avail);rem=k-len(prev)
  assert 0<rem<=len(left) and len(prev)==len(set(prev))
  if rule=='G':rule=self.gate(k)
  if rule=='earliest':new=left[:rem]
  elif rule=='latest':new=left[-rem:]
  elif rule=='spaced':new=left[((np.arange(rem)+.5)*len(left)/rem).astype(int)]
  elif rule in ['random','quota','balanced']:
   new=left[draw(self.t[left],rem,self.o,r,rule)]
  elif rule=='center':new=left[center(self.a[left],rem)]
  elif rule=='coverage':
   new=left[np.asarray(coverage_order(pd.DataFrame(self.a[left],columns=F),np.tile([1,2,3],(len(left),1)),rem),int)]
  else:
   assert rule in ['P','F','L','U','B','Q']
   new=[]
   if rule=='Q':
    ideal=rem*(c-cnt)/len(left)
    alloc=np.floor(ideal).astype(int)
    idx=np.lexsort((-self.last,-(ideal-alloc)))
    alloc[idx[:rem-alloc.sum()]]+=1
    for j in np.flatnonzero(alloc):new.extend(np.flatnonzero((g==j)&avail)[-alloc[j]:])
   else:
    wt=self.freq.copy() if rule=='F' else self.w.copy()
    if rule=='B':
     assert len(grades)==len(prev)
     for j in set(g[prev]):
      if len(set(np.asarray(grades)[g[prev]==j]))>1:wt[j]*=2
    for _ in range(rem):
     score=wt/(1+(1 if rule=='U' else 3)*cnt)
     score[cnt>=c]=-1
     j=self.priority[score[self.priority].argmax()]
     options=np.flatnonzero((g==j)&avail)
     if rule!='L' and cnt[j]:
      known=self.a[(g==j)&~avail,1]
      fresh=options[~np.isin(self.a[options,1],known)]
      if len(fresh):options=fresh
     ix=options[-1];avail[ix]=False;cnt[j]+=1;new.append(ix)
  result=np.r_[np.asarray(prev,int),np.asarray(new,int)]
  assert len(result)==len(np.unique(result))==k and result.min()>=0 and result.max()<n
  return result
if __name__=='__main__':train(int(sys.argv[1]))
