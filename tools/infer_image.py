#!/usr/bin/env python3
"""Run the selected model; output raw relative inverse-depth and preview."""
import argparse,sys
from pathlib import Path
import cv2,numpy as np,torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'DepthAnythingAC'))
import torchhub.facebookresearch_dinov2_main.hubconf as hub
original=hub.dinov2_vits14
# The strict full checkpoint already contains all encoder tensors; skip initial external download.
def local_vits14(*args,**kwargs):
 kwargs['pretrained']=False
 return original(*args,**kwargs)
hub.dinov2_vits14=local_vits14
from depth_anything.dpt import DepthAnything_AC

def main():
 p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('--seed',type=int,choices=[123,124,125],default=123);p.add_argument('--output',type=Path,default=Path('prediction'));p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--weights',type=Path,help='Path to final .pth checkpoint');a=p.parse_args()
 device='cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)
 if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 image=cv2.imread(str(a.image),cv2.IMREAD_COLOR)
 if image is None:raise FileNotFoundError(a.image)
 h,w=image.shape[:2];scale=518/min(h,w);nh=((int(h*scale)+13)//14)*14;nw=((int(w*scale)+13)//14)*14;rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB).astype(np.float32)/255;rgb=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_CUBIC);rgb=(rgb-np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32);x=torch.from_numpy(rgb.transpose(2,0,1).copy())[None].to(device)
 cfg={'encoder':'vits','features':64,'out_channels':[48,96,192,384],'version':'v2'};model=DepthAnything_AC(cfg);weight=a.weights or ROOT/f'weights/seed_{a.seed}.pth';model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);model.to(device).eval()
 with torch.inference_mode():y=F.interpolate(model(x)['out'][:,None],size=(h,w),mode='bilinear',align_corners=True)[0,0].cpu().numpy()
 if not np.isfinite(y).all():raise RuntimeError('Non-finite prediction')
 a.output.parent.mkdir(parents=True,exist_ok=True);np.save(str(a.output)+'.npy',y);normal=((y-y.min())/(y.max()-y.min()+1e-8)*255).astype(np.uint8);cv2.imwrite(str(a.output)+'.png',cv2.applyColorMap(normal,cv2.COLORMAP_INFERNO));print(f'device={device} shape={y.shape} range=[{y.min():.6g},{y.max():.6g}]');print(f'saved {a.output}.npy and {a.output}.png; output is relative inverse depth, not metres')
if __name__=='__main__':main()
