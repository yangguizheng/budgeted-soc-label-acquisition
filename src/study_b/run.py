from policy import *
import time
main=['P','F','L','U','Q','G','earliest','latest','spaced','quota','balanced','random','coverage','center']
stream=['P','F','Q','G','B','latest','spaced','quota','random']
def actions(rules):
 return [(pol,r) for pol in rules for r in range(10 if pol in ('quota','random','balanced') else 1)]
class Record:
 def __init__(self):
  self.rows=[];self.choices=[]
 def add(self,scenario,o,fold,m,k,dec,idx,tr,pr,hits,b,tag='early',unit=None):
  assert pr.shape==(len(dec),len(tr)) and hits.shape==pr.shape
  nc=2 if tag=='nad' else 3
  cm=np.bincount((tr*nc+pr+(nc*nc)*np.arange(len(dec))[:,None]).ravel(),minlength=len(dec)*nc*nc).reshape(len(dec),-1)
  assert (cm.sum(1)==len(tr)).all()
  info=(scenario,o,o if unit is None else unit,fold,m,k,tag,len(tr),b.d,b.tv,b.gate(k),b.n)
  hit=hits.sum(1)
  uniq=1+(np.diff(np.sort(b.t[idx],axis=1),axis=1)!=0).sum(1)
  for j,(pol,r) in enumerate(dec):
   self.rows.append((*info,pol,r,hit[j],uniq[j],*cm[j]))
   if tag!='mixed':
    self.choices.append((scenario,o,m,k,pol,r,idx[j].astype('int32')))
 def save(self,tag,nc=3):
  cols='scenario org unit fold M k model queries types tv route pool policy draw hit distinct'.split()+['c'+str(i) for i in range(nc*nc)]
  pd.DataFrame(self.rows,columns=cols).to_parquet('out/'+tag+'.parquet',index=False)
  pd.DataFrame(self.choices,columns='scenario org M k policy draw indices'.split()).to_parquet('out/'+tag+'_choices.parquet',index=False)
  print(tag,len(self.rows),flush=True)
def guide(v,f):
 d=data('snap')
 train=d[d.fold!=f].reset_index(drop=True)
 x=(d if v=='D' else pd.read_parquet('cache/'+v+'.parquet')).query('fold==@f').reset_index(drop=True)
 assert not set(train.OrgId)&set(x.OrgId)
 voc={}
 for col in F:
  c=train[col].value_counts()
  voc[col]=pd.Index(sorted(c[c>=(1 if col=='cat' else 10)].index))
 enc=pd.DataFrame({c:voc[c].get_indexer(x[c]).astype('int32') for c in F})
 base=lgb.Booster(model_file=str(R3/f'snap_{f}.txt' if f<5 else R4/'base0.txt'))
 p=base.predict(enc,num_threads=1)
 if v=='D':
  cache=np.load(R3/f'snap_{f}.npz')
  np.testing.assert_allclose(p,cache['prob'],rtol=0,atol=1e-10)
 stack=lgb.Booster(model_file=str(R3/f'snap{f}_early.txt' if f<5 else R4/'main0.txt'))
 if v=='T':mixed=lgb.Booster(model_file=str(R3/f'snap{f}_mixed.txt'))
 rec=lgb.Booster(model_file=f'cache/rec{f}.txt')
 a=x[F].copy();a['cat']=enc.cat
 a=a.to_numpy(int);y=x.y.to_numpy(int);scale=np.ones((len(y),2),np.float32)
 prior=np.bincount(train.y,minlength=3)/len(train)
 trcat=voc['cat'].get_indexer(train.cat)
 trlab=train.y.to_numpy()
 ts=x.ts_first.to_numpy()
 log=Record()
 # Rebuild group profiles in matrices, with the original outer-fold normalization and BLAS path.
 def ref(m):
  if f==5:
   allcat=len(voc['cat'])+1
   r=np.load(R4/'ref20.npz')
   prof=[]
   for org,ix,_,_ in windows(x,20,10):
    z=np.bincount(np.where(a[ix,2]<0,len(voc['cat']),a[ix,2]),minlength=allcat)/len(ix)
    prof.append((org,z/np.linalg.norm(z)))
   sim=np.stack([v for org,v in prof])@r['profiles'].T
   idx=np.argsort(-sim,axis=1,kind="stable")[:,:20]
   return dict(zip([o for o,_ in prof],r['mix'][idx].mean(1)))
  ncat=len(voc['cat'])+int(a[:,2].min()<0)
  cats=np.eye(ncat)
  profiles={};mix={}
  for org,h,q,ix in windows(train,m):
   profiles[org]=cats[trcat[h]].mean(0)
   mix[org]=np.bincount(trlab[ix],minlength=3)/len(ix)
  for org,h,q,ix in windows(x,m):
   assert org not in profiles
   profiles[org]=cats[a[h,2]].mean(0)
  ids=np.array(sorted(profiles));A=np.array([profiles[i] for i in ids])
  A/=np.linalg.norm(A,axis=1,keepdims=True)
  mask=np.isin(ids,sorted(mix));sim=A@A[mask].T
  sim[ids[:,None]==ids[mask][None,:]]=-np.inf
  idx=np.argsort(-sim,axis=1,kind="stable")[:,:20]
  labels=np.stack([mix[i] for i in ids[mask]])
  return dict(zip(ids,labels[idx].mean(1)))
 refs={m:ref(m) for m in ([20] if v=='S' else MS)}
 def neighbor(h,m):
  # For the additional intermediate stage use the M=50 reference pool
  if m==75:
   cats=np.eye(len(voc['cat'])+int(a[:,2].min()<0))
   prof=cats[a[h,2]].mean(0)
   arr,mix=middle
   sim=(prof/np.linalg.norm(prof))@arr.T
   return mix[np.argsort(-sim,kind='stable')[:20]].mean(0)
  return refs[m][o]
 if v=='T':
  cats=np.eye(len(voc['cat'])+int(a[:,2].min()<0))
  blocks=list(windows(train,50))
  mat=np.stack([cats[trcat[w]].mean(0) for _,w,_,_ in blocks])
  mat/=np.linalg.norm(mat,axis=1,keepdims=True)
  middle=(mat,np.stack([np.bincount(trlab[ix],minlength=3)/len(ix) for _,_,_,ix in blocks]))
 def score(scenario,m,h,q,b,k,dec,idx,nbr,alt=False):
  assert ts[h].max()<ts[q].min() and np.all(idx<b.n)
  u=features(h,q,idx,a,y,p,prior,nbr,scale)
  assert np.allclose(u[:,0,4:7].sum(1),k)
  for tag,net in ([('early',stack),('mixed',mixed)] if alt else [('early',stack)]):
   z=net.predict(u.reshape(-1,38),num_threads=1).argmax(1).reshape(len(dec),len(q))
   log.add(scenario,o,f,m,k,dec,idx,y[q],z,u[:,:,28]>0,b,tag)
 for m in ([20] if v=='S' else MS):
  horizon=10 if v=='S' else 30
  w=list(windows(x,m,span=horizon))
  for o,h,later,ix in w:
   q=later[:horizon];nbr=neighbor(h,m)
   b=Batch(a[h],o,rec)
   for k in ([10] if v=='S' else [5,10,20]):
    dec=actions(main)
    idx=np.stack([b.choose(pol,k,r) for pol,r in dec])
    score('fixed',m,h,q,b,k,dec,idx,nbr,v=='T' and m==100 and k==10)
   if v!='T' or m!=100:continue
   for lag in [5,15]:
    cut=np.searchsorted(ts[h],ts[h[m-lag-1]],side='right')
    part=Batch(a[h[:cut]],o,rec)
    dec=actions(main)
    idx=np.stack([part.choose(pol,10,r) for pol,r in dec])
    score('delay'+str(lag),100,h,q,part,10,dec,idx,nbr)
   ends=[np.searchsorted(ts[h],ts[h[r-1]],side='right') for r in [50,75,100]]
   assert ends[-1]==len(h)
   prev={};front={};bought=None
   dec=actions(stream)
   for j,(when,k) in enumerate([(50,4),(75,7),(100,10)]):
    hh=h[:ends[j]];qq=h[ends[j]:ends[j+1]] if j<2 else q
    bh=Batch(a[hh],o,rec)
    for pol,r in dec:
     old=prev.get((pol,r),np.empty(0,int))
     lab=y[hh[old]] if pol=='B' else ()
     z=bh.choose(pol,k,r,old,lab)
     assert np.array_equal(z[:len(old)],old)
     prev[pol,r]=z
     if j==0:front[pol,r]=bh.choose(pol,10,r)
    if len(qq):
     nb=neighbor(hh,when)
     for mode,chosen,kk in [('roll',prev,k),('front',front,10)]:
      score(mode,when,hh,qq,bh,kk,dec,np.stack([chosen[key] for key in dec]),nb)
  print(v,f,m,len(w),len(log.rows),flush=True)
 log.save(v+str(f))
if __name__=='__main__':guide(sys.argv[1],int(sys.argv[2]))
