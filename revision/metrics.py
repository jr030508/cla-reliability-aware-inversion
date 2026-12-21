from pathlib import Path
import os,itertools,json
import pandas as pd,numpy as np
from scipy.stats import rankdata
from scipy.special import ndtri
base=Path(__file__).resolve().parent
os.chdir(base)
ex=base.parent/'code'
out=base/'runs'
res=base/'results';res.mkdir(exist_ok=True)
fig=base/'figures';fig.mkdir(exist_ok=True)
labels=['Rate_1','Rate_2','Rate_3','Rate_4','X','Y','Z']
tasks=['release_rate','horizontal_location','release_height']
seeds=list(range(42,49))
def save(rows,name):
 f=pd.DataFrame(rows)
 if 'N' in f and 'n' in f:f=f.rename(columns={'n':'n_test'})
 f.to_csv(res/(name+'.csv'),index=False,encoding='utf-8-sig');return f
def qtile(a,p):
 k=int(np.ceil((len(a)+1)*p))
 if k>len(a):raise ValueError('insufficient calibration')
 return np.partition(a,k-1,axis=0)[k-1]
def wilson(v):
 n=len(v)
 if not n:return np.nan,np.nan
 p=np.mean(v);z=ndtri(.975);a=z*z/n
 d=z*np.sqrt((p*(1-p)+a/4)/n)
 return (p+a/2-d)/(1+a),(p+a/2+d)/(1+a)
def rate(v):
 if not len(v):return dict(n=0,coverage=np.nan,lower=np.nan,upper=np.nan)
 lo,hi=wilson(v)
 return dict(n=len(v),covered=int(np.sum(v)),coverage=np.mean(v),lower=lo,upper=hi)
def transform(y,names=labels):
 z=y.astype(float).copy()
 for j,l in enumerate(names):
  if l not in ('X','Y'):z[...,j]=np.log10(z[...,j])
 return z
def stats(err,w,p=.9):
 score=2*w+2/(1-p)*np.maximum(err-w,0)
 return dict(**rate(err<=w),mae=err.mean(),mean_width=2*w.mean(),median_width=2*np.median(w),interval_score=score.mean())
def taskerr(delta):
 return np.stack([np.abs(delta[...,:4]).mean(-1),np.linalg.norm(delta[...,4:6],axis=-1),abs(delta[...,6])],-1)
def newdata(N=7):
 d=np.load(out/'design.npz')
 y=transform(d['truth'][np.r_[d['calibration'],d['test']]])
 return y,np.stack([np.load(out/f'joint{i}.npz')['pred'] for i in seeds[:N]])
def evaluate(y,P,names,series,comb,detail=True):
 # nonconformity score and widths in transformed coordinates
 r=[];quant=[];pair=[];indices=list(comb)
 m=P[indices].mean(0);err=abs(y-m)
 u=P[indices].std(0,ddof=1) if len(indices)>1 else np.zeros_like(err)
 tag=dict(series=series,N=len(indices),seeds='+'.join(str(seeds[i]) for i in indices))
 units=['km' if l in ['X','Y'] else 'log10_ratio' for l in names]
 if names==labels:
  e=np.column_stack([err,taskerr(y-m)])
  u=np.column_stack([u,taskerr(u)])
  names=names+tasks;units+=['log10_MAE','km_radius','log10_ratio']
 else:e=err
 boot=np.random.default_rng(20261214)
 cb=boot.integers(2000,size=(500,2000)) if detail else None
 tb=boot.integers(4000,size=(500,4000)) if detail else None
 for level in [.9,.95]:
  tag['level']=level
  for method in (['ordinary','adaptive'] if len(indices)>1 else ['ordinary']):
   # fixed additive floor in each output's native transformed unit
   scale=u+1e-8 if method=='adaptive' else np.ones_like(u)
   score=e[:2000]/scale[:2000];q=qtile(score,level);w=scale[2000:]*q
   for j,l in enumerate(names):
    row=dict(**tag,method=method,output=l,unit=units[j],q=q[j],mean_sd=u[2000:,j].mean(),**stats(e[2000:,j],w[:,j],level))
    r.append(row)
    if detail:
     qs=np.partition(score[:,j][cb],int(np.ceil(2001*level))-1,axis=1)[:,int(np.ceil(2001*level))-1]
     quant.append(dict(**tag,method=method,output=l,q=q[j],boot_lo=np.quantile(qs,.025),boot_hi=np.quantile(qs,.975),boot_cv=qs.std(ddof=1)/qs.mean()))
   J=min(7,len(names))
   r.append(dict(**tag,method=method,output='all_marginals_intersection',**rate((e[2000:,:J]<=w[:,:J]).all(1))))
   # simultaneous set with fixed training scales for constant-width scores
   if detail and J==7:
    unit_sd=np.load(out/'design.npz')['ysd'] if method=='ordinary' else np.ones(J)
    score_max=np.max(score[:,:J]/unit_sd,axis=1)
    qsim=qtile(score_max,level)
    r.append(dict(**tag,method=method,output='simultaneous_max',q=qsim,**rate((e[2000:,:J]<=qsim*unit_sd*scale[2000:,:J]).all(1))))
   if detail:
    s=2*w+2/(1-level)*np.maximum(e[2000:]-w,0)
    if method=='ordinary':ordinary=(s,w)
    else:
     for j,l in enumerate(names):
      for var,delta in [('interval_score',s[:,j]-ordinary[0][:,j]),('width',2*(w[:,j]-ordinary[1][:,j]))]:
       low,high=np.quantile(delta[tb].mean(1),[.025,.975])
       pair.append(dict(**tag,output=l,metric=var,adaptive_minus_ordinary=delta.mean(),lo=low,hi=high))
 return r,quant,pair
def corr(a,b):
 a=a-a.mean(0);b=b-b.mean(0)
 return (a*b).mean(0)/(a.std(0)*b.std(0))
def stability():
 y,P=newdata()
 rows=[];quant=[];pair=[];disp={};allr=[];adequacy=[]
 for n in range(1,8):
  for c in itertools.combinations(range(7),n):
   detailed=c in [(0,1,2),tuple(range(7))]
   r,q,b=evaluate(y,P,labels,'replication_S3',c,detailed)
   allr+=r
   if detailed:rows+=r;quant+=q;pair+=b
   if n>=2:
    ss=P[list(c),2000:];u=ss.std(0,ddof=1)
    if n==3:disp[c]=u
    err=abs(y[2000:]-ss.mean(0))
    rho=corr(rankdata(u,axis=0),rankdata(err,axis=0))
    for j,l in enumerate(labels):adequacy.append(dict(N=n,seeds=r[0]['seeds'],output=l,rho_sd_error=rho[j],mean_sd=u[:,j].mean()))
 save(rows,'replication_CP');save(quant,'replication_quantiles');save(pair,'replication_paired')
 save(adequacy,'uncertainty_error')
 f=save(allr,'all_subsets')
 save(f.groupby(['N','method','level','output']).agg(count=('coverage','size'),coverage=('coverage','median'),minimum=('coverage','min'),maximum=('coverage','max'),mae=('mae','median'),mean_width=('mean_width','median'),interval_score=('interval_score','median'),q=('q','median')).reset_index(),'convergence')
 ranks={c:rankdata(v,axis=0) for c,v in disp.items()}
 pairs=[]
 for a,b in itertools.combinations(disp,2):
  if set(a)&set(b):continue
  x,z=disp[a],disp[b];rx,rz=ranks[a],ranks[b]
  rho=corr(rx,rz);pear=corr(x,z)
  ccc=2*((x-x.mean(0))*(z-z.mean(0))).mean(0)/(x.var(0)+z.var(0)+(x.mean(0)-z.mean(0))**2)
  for j,l in enumerate(labels):
   pairrow=dict(output=l,A='+'.join(str(i+42) for i in a),B='+'.join(str(i+42) for i in b),spearman=rho[j],pearson=pear[j],ccc=ccc[j],
    symmetric_relative_difference=np.median(2*abs(x[:,j]-z[:,j])/(x[:,j]+z[:,j]+1e-12)))
   for pct in [10,20]:
    k=40*pct
    l1=np.argsort(x[:,j],kind='stable')[-k:];l2=np.argsort(z[:,j],kind='stable')[-k:]
    pairrow[f'top{pct}_overlap']=len(np.intersect1d(l1,l2))/k
   pairs.append(pairrow)
 assert len(pairs)==490
 f=save(pairs,'disjoint_pairs')
 # Conditional uncertainty over test cases only, preserving dependence of all 70 contrasts
 keys=list(disp);ia,ib=map(np.array,zip(*[(i,j) for i,j in itertools.combinations(range(35),2) if not set(keys[i])&set(keys[j])]))
 rng=np.random.default_rng(20261214)
 weights=rng.multinomial(4000,np.ones(4000)/4000,500)
 summary=[]
 for j,l in enumerate(labels):
  t=f[f.output==l];X=np.stack([disp[k][:,j] for k in keys])
  # weighted midranks using paired test-case resamples
  rr=rankdata(X,axis=1);order=np.argsort(X,axis=1)
  bins=np.stack([np.unique(x,return_inverse=True)[1] for x in X])
  index=bins+np.arange(35)[:,None]*4000
  counts=np.bincount(index.ravel(),minlength=35*4000)
  tied=counts.max()>1
  br=[];bc=[]
  for w in weights:
   if tied:
    freq=np.bincount(index.ravel(),weights=np.broadcast_to(w,X.shape).ravel(),minlength=35*4000).reshape(35,4000)
    R=(np.cumsum(freq,axis=1)-freq*.5).ravel()[index]-2000
   else:
    a=w[order];R=np.empty_like(X)
    np.put_along_axis(R,order,np.cumsum(a,axis=1)-a*.5-2000,axis=1)
   cov=(R*w)@R.T/4000
   br.append(np.median(cov[ia,ib]/np.sqrt(cov[ia,ia]*cov[ib,ib])))
   mu=X@w/4000;cov=(X*w)@X.T/4000-np.outer(mu,mu)
   bc.append(np.median(2*cov[ia,ib]/(cov[ia,ia]+cov[ib,ib]+(mu[ia]-mu[ib])**2)))
  summary.append(dict(output=l,**t.median(numeric_only=True).to_dict(),rho_min=t.spearman.min(),rho_max=t.spearman.max(),rho_l=np.quantile(br,.025),rho_h=np.quantile(br,.975),ccc_l=np.quantile(bc,.025),ccc_h=np.quantile(bc,.975)))
 save(summary,'stability')
if __name__=='__main__':
 stability()
