from run import *
def collect():
 a=pd.read_parquet(R4/'nad.parquet')
 ts=a.UNIXtime.to_numpy()
 assert (np.diff(ts)>=0).all()
 edges=np.r_[0,np.flatnonzero(np.diff(ts//3600))+1,len(ts)]
 rows=[];idx=[]
 for l,r in zip(edges[:-1],edges[1:]):
  if r-l<260:continue
  end=l+np.searchsorted(ts[l:r],ts[l+99],side='right')
  if r-end<160:continue
  new=end+np.searchsorted(ts[end:r],ts[end+29],side='right')
  if r-new<130:continue
  assert ts[new]>ts[end+29] and ts[new]//3600==ts[l]//3600
  mid=new+np.searchsorted(ts[new:r],ts[new+99],side='right')
  if mid>=r:continue
  assert ts[mid]>ts[mid-1]
  hr=int(ts[l]//3600)
  rows.append((hr,(ts[l]//86400-ts[0]//86400)//7,l,end,new,mid,min(mid+30,r)))
  idx.extend(range(new,min(mid+30,r)))
 b=pd.DataFrame(rows,columns='hr week orig end new mid stop'.split())
 b.to_parquet('cache/extra.parquet',index=False)
 a.iloc[idx].to_parquet('cache/groups.parquet',index=False)
 print('hours blocks rows',len(b),b.week.nunique(),len(idx))
def scorepart(f):
 b=pd.read_parquet('cache/extra.parquet')
 x=pd.read_parquet('cache/groups.parquet')
 a=x[['SignatureID','Proto']].to_numpy(int);y=x.Label.to_numpy(int)
 rec=lgb.Booster(model_file='cache/rec5.txt')
 recs=Record();start=0
 dec=actions(['P','F','Q','G','latest','quota','spaced','random'])
 for i,u in enumerate(b.itertuples()):
  l=start;start+=u.stop-u.new
  if i%6!=f:continue
  m=l+u.mid-u.new
  h=a[l:m];q=a[m:start]
  batch=Batch(h,u.hr,rec)
  idx=np.stack([batch.choose(pol,10,r) for pol,r in dec])
  lab=y[l+idx]*2-1
  pred=np.broadcast_to(lab.sum(1)[:,None]>0,(len(dec),len(q))).copy()
  for col in (1,0):
   same=h[idx,col][:,None,:]==q[None,:,col,None]
   pred=np.where(same.any(-1),(same*lab[:,None,:]).sum(-1)>0,pred)
  recs.add('fixed',u.hr,5,100,10,dec,idx,y[m:start],pred.astype(int),same.any(-1),batch,'nad',u.week)
 assert start==len(x)
 recs.save('N'+str(f),2)
if __name__=='__main__':
 if len(sys.argv)==1:collect()
 else:scorepart(int(sys.argv[1]))
