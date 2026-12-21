"""Independent prospective input-only calibration on frozen S3 predictions."""
from metrics import *
import sys
from fit_validate_gate import fit_monotone_logistic,predict_risk
config=json.loads((base/'gate_config.json').read_text())
def auc(y,s):
 n=y.sum()
 if n==0 or n==len(y):return np.nan
 return (rankdata(s)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def triage(fail,score,tau,block,covered):
 action=np.where(block,2,(score>tau).astype(int))
 acc=action==0
 out=dict(total=len(fail),accept=acc.mean(),flag=(action==1).mean(),reject=(action==2).mean(),before=fail.mean(),auc=auc(fail,score),high_n=int(fail.sum()),accepted_n=int(acc.sum()),missed_n=int((acc&fail).sum()),false_negative=(acc[fail].mean() if fail.any() else np.nan),risk=fail[acc].mean() if acc.any() else np.nan,accepted_coverage=covered[acc].mean() if acc.any() else np.nan,all_coverage=covered.mean())
 out['risk_lo'],out['risk_hi']=wilson(fail[acc]);out['cov_lo'],out['cov_hi']=wilson(covered[acc])
 if acc.any():
  # paired risk change on the same test cases
  diff=acc*(fail.astype(float)-out['risk'])/acc.mean()-(fail.astype(float)-out['before'])
  half=1.95996398454*diff.std(ddof=1)/np.sqrt(len(fail))
  out.update(risk_change=out['risk']-out['before'],change_low=out['risk']-out['before']-half,change_high=out['risk']-out['before']+half)
 return out,action
design=np.load(out/'design.npz')
Y=transform(design['truth'][np.r_[design['calibration'],design['test']]])
rng=np.random.default_rng(20261214)
pilot,fit,cut,cal=np.split(rng.permutation(2000),[400,1000,1400]);test=np.arange(2000,6000)
roles=['pilot','fit','threshold','conformal','test']
save([dict(sample_index=np.r_[design['calibration'],design['test']][i],role=r) for r,indices in zip(roles,[pilot,fit,cut,cal,test]) for i in indices],'gate_split')
def groups(z,j):
 if j in [4,5]:
  lo,hi=np.quantile(Y[pilot,4:6],[.2,.8],axis=0)
  return np.where(((z[:,4:6]<=lo)|(z[:,4:6]>=hi)).any(1),'boundary','central')
 if j==6:return np.array(['1-40','40-80','80-120'])[np.digitize(z[:,j],np.log10([40,80]),right=True)]
 edges=np.quantile(Y[pilot,j],[1/3,2/3])
 return np.array(['low','middle','high'])[np.digitize(z[:,j],edges,right=True)]
def grouped_width(errors,group,ix,level=.9):
 w=np.zeros(len(ix));qs=[]
 for g in np.unique(group[ix]):
  selected=cal[group[cal]==g];q=qtile(errors[selected if len(selected)>=30 else cal],level)
  w[group[ix]==g]=q;qs.append((g,len(selected),q))
 return w,qs
def evaluate_gate(tag,N):
 series=tag+str(N)
 plan=pd.read_csv(base/'reference/perturbations.csv').set_index('condition')
 data={}
 for name in plan.index:
  a=np.load(out/f'{tag}_{name}.npz')
  p=a['pred'][:N];m=p.mean(0);u=taskerr(p.std(0,ddof=1))
  data[name]=dict(m=m,u=u,err=taskerr(Y-m),a=float(a['availability']),weak=1-a['support'],latent=a['latent'],local=a['sensitivity'],med=taskerr(Y-np.median(p,0)))
 c=data['clean']
 fitnames=['clean','bias05','station96','time1','q01']
 # Every calibration row appears only once within each role
 train_condition=np.array(fitnames)[np.arange(len(fit))%len(fitnames)]
 cut_condition=np.array(['clean','bias05'])[np.arange(len(cut))%2]
 pars=[];gates=[];drift=[];mg=[];detail={};modelpar={}
 for j,t in enumerate(tasks):
  # use only pilot to estimate tolerances and feature scales in the new experiment
  tol=np.quantile(c['err'][pilot,j],.9)
  floor=max(np.median(c['u'][pilot,j])*.1,1e-6)
  q0=qtile(c['err'][pilot,j]/(c['u'][pilot,j]+floor),.90)
  for v in data.values():
   v['feat']=np.column_stack([np.full(len(Y),1-v['a']),v['weak'],np.log1p(v['latent']),np.log1p(v['u'][:,j]),np.log1p(q0*(v['u'][:,j]+floor)),np.log1p(v['local'][:,j])])
  Xf=np.stack([data[k]['feat'][i] for k,i in zip(train_condition,fit)])
  yf=np.array([data[k]['err'][i,j]>tol for k,i in zip(train_condition,fit)],float)
  gm=fit_monotone_logistic(Xf,yf,config['gate'])
  for v in data.values():v['risk']=predict_risk(v['feat'],gm)
  tau=np.quantile([data[k]['risk'][i] for k,i in zip(cut_condition,cut)],.9)
  risk_edges=np.quantile(c['risk'][cut],[.25,.5,.75])
  risk_bin=np.digitize(c['risk'],risk_edges)
  c_err=c['err'][:,j];qg=qtile(c_err[cal],.9)
  qr=np.array([qtile(c_err[cal[risk_bin[cal]==i]] if (risk_bin[cal]==i).sum()>=30 else c_err[cal],.9) for i in range(4)])
  modelpar[t]=dict(tau=tau,tolerance=tol,coef={k:np.asarray(v).tolist() for k,v in gm.items()},pilot_q=q0,floor=floor,risk_edges=risk_edges.tolist(),risk_widths=qr.tolist())
  for name,v in data.items():
   rs=v['risk'][test];w=qr[np.digitize(rs,risk_edges)]
   e=v['err'][test,j];block=bool(plan.loc[name,'protocol_reject'])
   value,act=triage(e>tol,rs,tau,block,e<=w)
   gates.append(dict(series=series,task=t,condition=name,tau=tau,tolerance=tol,**value))
   detail[name+'_'+str(j)+'_action']=act;detail[name+'_'+str(j)+'_risk']=rs
   detail[name+'_'+str(j)+'_error']=e
   delta=e-c_err[test]
   rng=np.random.default_rng(14122026)
   bdelta=delta[rng.integers(len(test),size=(500,len(test)))].mean(1)
   drift.append(dict(series=series,task=t,condition=name,mae=e.mean(),median_center_mae=v['med'][test,j].mean(),ratio=e.mean()/c_err[test].mean(),difference=delta.mean(),low=np.quantile(bdelta,.025),high=np.quantile(bdelta,.975),global_coverage=(e<=qg).mean(),risk_mondrian_coverage=(e<=w).mean(),mean_width=2*w.mean()))
  for col in ([0,1,2,3] if j==0 else [4,5] if j==1 else [6]):
   err=abs(Y[:,col]-c['m'][:,col])
   truthgroup=groups(Y,col);predgroup=groups(c['m'],col)
   detail['predgroup_'+str(col)]=predgroup[test]
   for method,group in [('global',np.zeros(len(Y),int)),('oracle_audit',truthgroup),('predicted',predgroup),('risk',risk_bin)]:
    w,qs=grouped_width(err,group,test)
    for key,nc,q in qs:pars.append(dict(series=series,output=labels[col],method=method,group=key,n_cal=nc,q=q))
    for family,subset in [('all',np.full(len(test),'all')),('truth',truthgroup[test]),('predicted',predgroup[test])]:
     for key in np.unique(subset):
      mask=subset==key
      mg.append(dict(series=series,output=labels[col],method=method,stratum=family,group=key,**stats(err[test][mask],w[mask])))
    detail[method+'_'+str(col)+'_halfwidth']=w
 save(pars,series+'_group_q');save(gates,series+'_gate');save(mg,series+'_mondrian');save(drift,series+'_sensitivity')
 np.savez_compressed(out/(series+'_audit.npz'),sample_index=design['test'],**detail)
 (res/(series+'_parameters.json')).write_text(json.dumps(modelpar,indent=2))
def compare():
 a,b=[np.load(out/f'repeat{n}_audit.npz') for n in [3,7]]
 rr=[]
 for name in pd.read_csv(base/'reference/perturbations.csv').condition:
  for j,t in enumerate(tasks):
   key=name+'_'+str(j)
   x,y=a[key+'_action'],b[key+'_action']
   err3=a[key+'_error'];err7=b[key+'_error']
   r,s=a[key+'_risk'],b[key+'_risk']
   rr.append(dict(task=t,condition=name,action_agreement=(x==y).mean(),risk_spearman=np.corrcoef(rankdata(r),rankdata(s))[0,1],N3_flag=(x==1).mean(),N7_flag=(y==1).mean(),N3_mae=err3.mean(),N7_mae=err7.mean()))
 save(rr,'N3_N7_gate_concordance')
if __name__=='__main__':
 for n in (3,7):evaluate_gate('repeat',n)
 compare()
