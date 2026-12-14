"""The final no-ordinal signed-relation objective (batch size 1)."""
import torch
import torch.nn.functional as F
from DepthAnythingAC.losses.depth_anything_loss import AffineInvariantLossV2

MOTION_FACTOR = 2.3078101592624707
SIGNED_WEIGHT = 4.197366412464901

def normalized_valid(prediction, mask):
    pred = F.interpolate(prediction[:, None], size=(37, 37), mode='bilinear', align_corners=False)[:, 0]
    valid = F.interpolate(mask[:, None].float(), size=(37, 37), mode='nearest')[:, 0] > .5
    if pred.shape[0] != 1 or int(valid.sum()) <= 1:
        raise ValueError('Expected batch size 1 and at least 2 valid pixels')
    points = pred[0][valid[0]]
    center = points.mean()
    return (points-center) / ((points-center).abs().mean()+1e-6), valid

def signed_relation(strong, teacher, mask):
    student, a = normalized_valid(strong, mask)
    target, b = normalized_valid(teacher.detach(), mask)
    if not torch.equal(a, b):
        raise ValueError('Student and teacher masks differ')
    residual = student-target
    return 2*(residual-residual.mean()).square().mean()

def final_loss(weak, strong, teacher, mask, motion_applied):
    criterion = AffineInvariantLossV2().to(weak.device)
    teacher = teacher.detach()
    kd = criterion(weak, teacher, mask, need_inverse=False)
    target = weak.detach() if motion_applied else weak
    consistency = criterion(strong, target, mask, need_inverse=False)
    relation = signed_relation(strong, teacher, mask)
    factor = MOTION_FACTOR if motion_applied else 1.0
    return (kd + factor*consistency + SIGNED_WEIGHT*relation)/3, {'kd':kd, 'consistency':consistency, 'signed_relation':relation}
