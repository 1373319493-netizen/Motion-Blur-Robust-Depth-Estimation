#!/usr/bin/env python3
"""Train the final model from V2 using existing frozen-teacher augmentation caches."""
import argparse,hashlib,json,os,random,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'DepthAnythingAC'))
import torchhub.facebookresearch_dinov2_main.hubconf as hub
old=hub.dinov2_vits14
def no_download(*args,**kwargs):
    kwargs['pretrained']=False
    return old(*args,**kwargs)
hub.dinov2_vits14=no_download
from depth_anything.dpt import DepthAnything_AC
from losses_current import final_loss

def seed(n):
    random.seed(n);np.random.seed(n);torch.manual_seed(n)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(n)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def save(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,temp);temp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--initial',type=Path,required=True,help='Depth Anything V2 ViT-S initial checkpoint');p.add_argument('--cache-dir',type=Path,required=True,help='Directory containing the original frozen-teacher training caches');p.add_argument('--seed',type=int,choices=[123,124,125],default=123);p.add_argument('--output',type=Path,required=True);p.add_argument('--max-updates',type=int,default=10240,help='Stop early for a smoke test; LR schedule remains 10240 steps');args=p.parse_args()
    if not 1<=args.max_updates<=10240:raise ValueError('max-updates must be 1..10240')
    if not torch.cuda.is_available():raise RuntimeError('This training entry was tested with CUDA; CUDA is required')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=json.loads((ROOT/f'configs/train_seed{args.seed}.json').read_text())['samples'];assert len(rows)==10240
    seed(123);model=DepthAnything_AC({'encoder':'vits','features':64,'out_channels':[48,96,192,384],'version':'v2'}).cuda();model.load_state_dict(torch.load(args.initial,map_location='cpu',weights_only=True),strict=True);model.requires_grad_(False);model.depth_head.requires_grad_(True);model.train();opt=torch.optim.AdamW(model.depth_head.parameters(),lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=.01);args.output.mkdir(parents=True,exist_ok=True);history=[];started=time.monotonic()
    for i in range(args.max_updates):
        ent=rows[i];path=args.cache_dir/ent['file']
        if sha(path)!=ent['sha256']:raise ValueError(f'Cache SHA256 mismatch: {path}')
        s=torch.load(path,map_location='cuda',weights_only=True)
        if s['image']!=ent['image'] or bool(s['motion_applied'])!=ent['motion_applied'] or int(s['severity'])!=ent['severity']:raise ValueError(f'Cache metadata mismatch: {path}')
        seed(600000+(args.seed-123)*10000+ent['position']);opt.zero_grad(set_to_none=True);weak=model(s['weak'])['out'];strong=model(s['strong'])['out'];loss,terms=final_loss(weak,strong,s['teacher'],s['mask'],bool(s['motion_applied']),(args.seed-123)*10000+ent['position'])
        if not torch.isfinite(loss):raise ValueError('Non-finite loss')
        loss.backward()
        if any(p.grad is not None for p in model.pretrained.parameters()):raise RuntimeError('Encoder unexpectedly received gradients')
        lr=opt.param_groups[0]['lr'];opt.step();opt.param_groups[0]['lr']=1e-6*(1-i/10240)**.9
        history.append({'step':i+1,'image':s['image'],'motion_applied':bool(s['motion_applied']),'severity':int(s['severity']),'lr_used':lr,'loss':float(loss.detach()),**{k:float(v.detach()) for k,v in terms.items()}})
        if (i+1)%100==0 or i+1==args.max_updates:print('TRAIN',args.seed,i+1,'/10240',round(time.monotonic()-started,1),'s',flush=True)
        if (i+1)%100==0 or i+1 in [512,1024,2048,4096,6144,8192,10240] or i+1==args.max_updates:
            save(args.output/'latest.pth',{'student':model.state_dict(),'optimizer':opt.state_dict(),'step':i+1,'seed':args.seed,'history':history});(args.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
            if i+1 in [512,1024,2048,4096,6144,8192,10240]:save(args.output/f'student_step_{i+1:05d}.pth',model.state_dict())
if __name__=='__main__':main()
