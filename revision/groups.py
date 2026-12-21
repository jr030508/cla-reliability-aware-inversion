from metrics import *
def audit():
 y,p=newdata()
 pairs=[]
 err=taskerr(p[:,2000:].mean(0)-y[2000:])
 draws=np.random.default_rng(20261214).integers(4000,size=(1000,4000))
 for title,other in [('first_three',taskerr(p[:3,2000:].mean(0)-y[2000:])),('all_triples_mean_loss',np.mean([taskerr(p[list(s),2000:].mean(0)-y[2000:]) for s in itertools.combinations(range(7),3)],axis=0))]:
  for j,t in enumerate(tasks):
   diff=err[:,j]-other[:,j]
   low,high=np.quantile(diff[draws].mean(1),[.025,.975])
   pairs.append(dict(comparison=title,task=t,N3=other[:,j].mean(),N7=err[:,j].mean(),relative_reduction=1-err[:,j].mean()/other[:,j].mean(),N7_minus_N3=diff.mean(),lower=low,upper=high))
 save(pairs,'prediction_gain')
 # Sensitivity at full calibration size. Boundaries for assignment and audit fixed by training data.
 d=np.load(out/'design.npz');tr=transform(d['truth'][d['train']])
 def bins(z,j):
  if j==6:return np.array(['1-40','40-80','80-120'])[np.digitize(z[:,6],np.log10([40,80]),right=True)]
  if j<4:return np.array(['low','mid','high'])[np.digitize(z[:,j],np.quantile(tr[:,j],[1/3,2/3]),right=True)]
  lo,hi=np.quantile(tr[:,4:6],[.2,.8],axis=0)
  return np.where(((z[:,4:6]<=lo)|(z[:,4:6]>=hi)).any(1),'boundary','central')
 rows=[];effects=[]
 for name,P in [('repeat3',p[:3]),('repeat7',p)]:
  z=P.mean(0)
  for j,l in enumerate(labels):
   e=abs(y[:,j]-z[:,j]);tg=bins(y,j);pg=bins(z,j)
   for mode,g in [('global',np.full(len(e),'all')),('oracle_audit',tg),('predicted',pg)]:
    w=np.zeros(4000)
    for group in np.unique(g):
     a=e[:2000][g[:2000]==group]
     assert len(a)>=30
     w[g[2000:]==group]=qtile(a,.9)
    for group in ['all',*np.unique(tg)]:
     mask=(tg[2000:]==group) if group!='all' else np.ones(4000,bool)
     rows.append(dict(series=name,output=l,method=mode,truth_band=group,**stats(e[2000:][mask],w[mask])))
     if mode=='predicted':
      dd=((e[2000:]<=w).astype(float)-(e[2000:]<=global_w).astype(float))[mask]
      boot=dd[np.random.default_rng(20261214).integers(len(dd),size=(500,len(dd)))].mean(1)
      effects.append(dict(series=name,output=l,truth_band=group,coverage_change=dd.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    if mode=='global':global_w=w
 save(rows,'full_calibration_mondrian');save(effects,'full_calibration_paired')

if __name__=='__main__':audit()
