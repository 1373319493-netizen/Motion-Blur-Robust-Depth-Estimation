"""Final 1+2+new3 objective with original AC spatial relationship."""
import torch
import torch.nn.functional as F
from DepthAnythingAC.losses.depth_anything_loss import AffineInvariantLossV2

MOTION_FACTOR=2.3078101592624707
ORDINAL_WEIGHT=0.30

def spatial_relation(prediction,shape=(37,37)):
    depth=F.interpolate(prediction.unsqueeze(1),size=shape,mode='bilinear',align_corners=False).squeeze(1)
    batch=depth.shape[0];h,w=shape
    grid=torch.stack(torch.meshgrid(torch.arange(h,device=depth.device),torch.arange(w,device=depth.device),indexing='ij'),dim=-1).reshape(h*w,2)
    positions=grid[:,None,:]-grid[None,:,:]
    positions=torch.sqrt((positions**2).sum(dim=-1)).unsqueeze(0).expand(batch,-1,-1)
    positions=(positions-positions.min())/(positions.max()-positions.min()+1e-6)+1e-6
    depth=depth.reshape(batch,h*w)
    diff=(depth[:,None,:]-depth[:,:,None]).abs()
    return torch.sqrt(positions**2+diff**2)

def normalize(q):
    center=q.mean((-2,-1),keepdim=True)
    return (q-center)/((q-center).abs().mean((-2,-1),keepdim=True)+1e-6)

def ordinal_loss(student,teacher,position,temperature=.2):
    if student.shape!=teacher.shape or student.shape[0]!=1:raise ValueError('Expected matching tensors and batch size 1')
    s=F.interpolate(normalize(student)[:,None],size=(74,74),mode='bilinear',align_corners=False)[0,0]
    t=F.interpolate(normalize(teacher.detach())[:,None],size=(74,74),mode='bilinear',align_corners=False)[0,0]
    gen=torch.Generator(device=s.device);gen.manual_seed(900000+position);hard=[]
    for radius in [1,4]:
        for axis in [0,1]:
            if axis==0:sd=(s[:-radius,:]-s[radius:,:]).flatten();td=(t[:-radius,:]-t[radius:,:]).flatten()
            else:sd=(s[:,:-radius]-s[:,radius:]).flatten();td=(t[:,:-radius]-t[:,radius:]).flatten()
            with torch.no_grad():
                nonzero=torch.nonzero(td.abs()>1e-6).flatten()
                if nonzero.numel()==0:continue
                k=max(1,int(nonzero.numel()*.9));candidates=nonzero[torch.topk(td[nonzero].abs(),k,sorted=False).indices]
                count=min(256,candidates.numel());chosen=candidates[torch.randperm(candidates.numel(),device=s.device,generator=gen)[:count]]
            hard.append(F.softplus(-td[chosen].sign()*sd[chosen]/temperature).mean())
    return torch.stack(hard).mean() if hard else student.sum()*0

def final_loss(weak,strong,teacher,mask,motion_applied,position):
    teacher=teacher.detach();criterion=AffineInvariantLossV2().to(weak.device)
    kd=criterion(weak,teacher,mask,need_inverse=False)
    consistency=criterion(strong,weak.detach() if motion_applied else weak,mask,need_inverse=False)
    relation=F.mse_loss(spatial_relation(strong),spatial_relation(teacher))
    ordinal=ordinal_loss(strong,teacher,position) if motion_applied else strong.sum()*0
    factor=MOTION_FACTOR if motion_applied else 1.0
    return (kd+factor*consistency+relation)/3+ORDINAL_WEIGHT*ordinal, {'kd':kd,'consistency':consistency,'relation':relation,'ordinal':ordinal}
