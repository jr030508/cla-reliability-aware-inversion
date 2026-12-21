"""Generate monitoring perturbations once. All models see identical inputs within each condition."""
import torch
from metrics import taskerr,newdata,res,save
from train import *
import h5py
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
@torch.no_grad()
def load(seed,legacy):
 net=CLA(7)
 assert not legacy
 net.load_state_dict(torch.load(out/f'joint{seed}.pt',map_location='cpu',weights_only=True))
 return net.cuda().eval()
@torch.no_grad()
def forward(net,X,emb=False):
 acc=[]
 if emb:
  def hook(layer,args,output):acc.append(args[0].float())
  handle=net.fc[0].register_forward_hook(hook)
 xx=torch.tensor(it.transform(X),device='cuda')
 if legacy:pred=torch.cat([net(z) for z in xx.split(128)])
 else:pred=infer(net,xx)
 vals=pred.cpu().numpy().astype(float)*design['ysd']+design['ymean']
 if emb:
  handle.remove()
  return vals,torch.cat(acc).cpu().numpy().astype(float)
 return vals
def varied(x,seed,keep=136,missing=0,bias=0):
 r=np.random.default_rng(seed);a=x.copy()
 if keep<136:
  drop=r.random((len(a),136)).argsort(axis=1)[:,keep:]
  a[np.arange(len(a))[:,None],:,drop]=0
 if missing:
  start=r.integers(0,13-missing,len(a));a[np.arange(len(a))[:,None],start[:,None]+np.arange(missing),:]=0
 if bias:a*=np.exp(r.normal(-bias*bias/2,bias,(len(a),1,136)))
 return a
def process(x,tag):
 models=[load(i,legacy) for i in range(42,45 if legacy else 49)]
 train_ids=np.random.default_rng(1401).choice(design['train'],5000,False)
 _,E=forward(models[0],d.X[train_ids],True)
 cov=np.cov(E.T);inv=np.linalg.pinv(.9*cov+.1*np.trace(cov)/64*np.eye(64));mu=E.mean(0)
 check=newdata()[1]
 for k,(name,lim,keep,missing,bias) in enumerate(plan):
  dst=out/f'{tag}_{name}.npz'
  if dst.exists():continue
  xx=varied(x,1444+k,keep,missing,bias)
  if lim>0:xx[xx<lim]=0.
  pred,ep=forward(models[0],xx,True)
  p=np.stack([pred]+[forward(net,xx) for net in models[1:]])
  if name=='clean':
   diff=abs(check-p)
   print(tag,'compared to saved predictions maxima',diff.max((0,1)),flush=True)
   save([dict(output=l,max_abs_diff=diff[:,:,j].max(),mean_abs_diff=diff[:,:,j].mean()) for j,l in enumerate(labels)],tag+'_prediction_check')
   # Original TF predictions are a precision diagnostic. Use a fresh, matched
   # zero-cutoff run in all paired contrasts, never subtract across engines.
   if not legacy:assert diff.max()<.0001
   assert np.isfinite(diff).all()
  latent=np.sqrt(np.maximum(0,((ep-mu)@inv*(ep-mu)).sum(1)))
  sens=np.mean([taskerr(forward(models[0],varied(xx,142000+v,129,0,.02))-pred) for v in range(2)],axis=0)
  np.savez(dst,pred=p,latent=latent,sensitivity=sens,support=(xx>0).mean((1,2)),availability=keep/136*(12-missing)/12)
  print(tag,name,'complete',flush=True)
if __name__=='__main__':
 torch.manual_seed(42)
 design=np.load(out/'design.npz')
 d=load_dataset(base.parent/'data/simulated/data_s3.csv.gz',12,136,labels)
 it=InputTransformer().fit(d.X[design['train']]);assert np.array_equal(it.scaler.mean_,design['xmean'])
 x=d.X[np.r_[design['calibration'],design['test']]]
 pos=x[:2000][x[:2000]>0];q1,q5,q10=np.quantile(pos,[.01,.05,.1])
 scenarios=[('clean',0),('air60',.2),('post',.37),('est20low',.8*np.sqrt(3)),('air10',1.5),('est20high',2.4),('mirion',3.7),('q01',q1),('q05',q5),('q10',q10)]
 plan=[(key,c,136,0,0.) for key,c in scenarios]+[('bias05',0,136,0,.05),('bias10',0,136,0,.10),('bias20',0,136,0,.20),('station96',0,96,0,0),('station32',0,32,0,0),('time1',0,136,1,0),('time3',0,136,3,0)]
 save([dict(condition=name,cutoff=lim,retained=keep,time_lost=missing,bias_sigma=bias,cal_fraction_removed=(pos<lim).mean(),test_fraction_positive_removed=((x[2000:]>0)&(x[2000:]<lim)).sum()/(x[2000:]>0).sum(),test_fraction_all_removed=((x[2000:]>0)&(x[2000:]<lim)).mean(),protocol_reject=int(keep<136 or missing>0 or lim>q1)) for name,lim,keep,missing,bias in plan],'perturbations')
 print('positive reference',q1,q5,q10,flush=True)
 for tag in sys.argv[1:]:
  legacy=tag=='archived'
  assert tag=='repeat'
  process(x,tag)
