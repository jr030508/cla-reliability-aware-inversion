from pathlib import Path
import torch, torch.nn as nn, numpy as np, pandas as pd, sys,os,time,json,hashlib,copy
base=Path(__file__).resolve().parent
os.chdir(base)
ex=base.parent/'code'
sys.path.insert(0,str(ex))
from data_pipeline import load_dataset,InputTransformer,TargetTransformer,sha256_file
labels=['Rate_1','Rate_2','Rate_3','Rate_4','X','Y','Z']
out=base/'runs';out.mkdir(exist_ok=True)
torch.set_num_threads(4)
dev='cuda'
torch.backends.cudnn.allow_tf32=True
torch.backends.cuda.matmul.allow_tf32=True
def data():
 file=base.parent/'data/simulated/data_s3.csv.gz'
 import gzip
 with gzip.open(file,'rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()=='1d3aab2ddee90f62885797d52bf0b53cd456b89a7e79cc9397aeb7342f098e80'
 d=load_dataset(file,12,136,labels)
 split=np.load(out/'design.npz')
 idx={k:split[k] for k in ['train','validation','calibration','test']}
 assert np.array_equal(np.sort(np.concatenate(list(idx.values()))),np.arange(20000))
 tr=idx['train']
 it=InputTransformer().fit(d.X[tr]);tt=TargetTransformer(labels).fit(d.y[tr])
 assert np.array_equal(d.y,split['truth'])
 assert np.allclose(it.scaler.mean_,split['xmean'])
 return idx,torch.tensor(it.transform(d.X),device=dev),tt.transform(d.y),d.y
class CLA(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.conv=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,48,3,padding=1),nn.ReLU()).to(memory_format=torch.channels_last)
  self.l1=nn.LSTM(136*48,128,batch_first=True)
  self.l2=nn.LSTM(128,64,batch_first=True)
  self.dropout=nn.Dropout(0.2);self.att=nn.Linear(64,1)
  self.fc=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,n))
  for m in self.modules():
   if isinstance(m,(nn.Conv2d,nn.Linear)):nn.init.xavier_uniform_(m.weight);nn.init.zeros_(m.bias)
   if isinstance(m,nn.LSTM):
    nn.init.xavier_uniform_(m.weight_ih_l0);nn.init.orthogonal_(m.weight_hh_l0)
    nn.init.zeros_(m.bias_ih_l0);nn.init.zeros_(m.bias_hh_l0)
    m.bias_hh_l0.requires_grad_(False)
    m.bias_ih_l0.data[m.hidden_size:2*m.hidden_size].fill_(1)
  if n==7:assert sum(p.numel() for p in self.parameters() if p.requires_grad)==3478520
 def forward(self,x):
  z=self.conv(x[:,None]).permute(0,2,3,1).reshape(-1,12,136*48)
  z=self.l2(self.dropout(self.l1(z)[0]))[0]
  return self.fc((z*torch.softmax(torch.tanh(self.att(z)),1)).mean(1))
@torch.no_grad()
def infer(net,x):
 net.eval()
 with torch.autocast('cuda',dtype=torch.float16):
  return torch.cat([net(z).float() for z in x.split(128)])
def run(mode,seed,idx,x,scaled,truth):
 key=mode+str(seed)
 if (out/(key+'.npz')).exists():return
 torch.manual_seed(seed);np.random.seed(seed)
 tr=idx['train'];val=idx['validation']
 joint=mode=='joint'
 s=scaled if joint else scaled[:,6:]
 z=truth[tr,-1];mu=z.mean();sig=z.std()
 if mode=='linear':s=((truth[:,6:]-mu)/sig).astype('float32')
 y=torch.as_tensor(s,device=dev)
 train=torch.tensor(tr,device=dev);xx=x[val];yy=y[val]
 model=CLA(s.shape[1]).cuda()
 init=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
 lr=torch.tensor(3e-4,device=dev)
 opt=torch.optim.Adam(model.parameters(),lr=lr,eps=1e-7,fused=True,capturable=True)
 ix=train[:64].clone()
 mask=torch.ones(64,1,device=dev)
 def step():
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.float16,cache_enabled=False):
   loss=((model(x[ix]).float()-y[ix]).abs()*mask).mean()
  (loss*128).backward()
  torch._foreach_mul_([p.grad for p in model.parameters() if p.grad is not None],1/128)
  opt.step()
  return loss.detach()
 t=time.time();print(key,'start',init,flush=True)
 best=float('inf');plateau=best;wait=0;hist=[]
 g=None;graph=os.environ.get('GRAPH','1')=='1'
 for epoch in range(1,301):
  model.train()
  order=train[torch.randperm(len(tr),device=dev)]
  batches=torch.cat([order,order[:32]]).reshape(-1,64)
  losses=[];mask.fill_(1)
  for i,b in enumerate(batches):
   ix.copy_(b)
   if i==187:mask[:32].fill_(2);mask[32:].zero_()
   if graph and epoch==1 and i==5:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):gl=step()
   if g is not None:
    g.replay();losses.append(gl.clone())
   else:losses.append(step())
  vl=(infer(model,xx)-yy).abs().mean().item()
  tl=torch.stack(losses).mean().item()
  if not np.isfinite(vl+tl):raise RuntimeError('nonfinite loss')
  hist.append([epoch,tl,vl,lr.item(),time.time()-t])
  if vl<best:
   best=vl;be=epoch;state=copy.deepcopy(model.state_dict())
  if vl<plateau-1e-4:plateau=vl;wait=0
  else:wait+=1
  if wait>=8:lr.fill_(max(lr.item()/2,1e-6));wait=0
  if epoch<=3 or epoch%5==0 or epoch-be>=25:
   print(key,epoch,'train %.5f val %.5f best %d %.5f elapsed %.1f'%(tl,vl,be,best,time.time()-t),flush=True)
   pd.DataFrame(hist,columns=['epoch','train_mae','validation_mae','lr','seconds']).to_csv(out/(key+'.csv'),index=False)
  if epoch-be>=25:break
 model.load_state_dict(state)
 torch.save(state,out/(key+'.pt'))
 pred=infer(model,x[np.r_[idx['calibration'],idx['test']]]).cpu().numpy().astype(float)
 design=np.load(out/'design.npz')
 if joint:pred=pred*design['ysd']+design['ymean']
 elif mode=='linear':pred=pred*sig+mu
 else:pred=10**(pred*design['ysd'][-1]+design['ymean'][-1])
 np.savez(out/(key+'.npz'),pred=pred,seed=seed,init=init,best_epoch=be,best_val=best,seconds=time.time()-t)
 print(key,'FINISH',time.time()-t,flush=True)
if __name__=='__main__':
 print(torch.__version__,torch.cuda.get_device_name(),flush=True)
 args=data()
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):
  for seed in range(42,49):run('joint',seed,*args)
 print('DONE',flush=True)
