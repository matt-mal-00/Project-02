"""
setup_stubs.py - writes minimal stand-ins into a clone of https://github.com/Stanford-TML/EDGE so that its
sampling code can be TIMED on a recent Python (3.13). Only used for the latency measurement in Section 3.1.
  * pytorch3d.transforms  -> pure-PyTorch rotation conversions (the original package does not build on Python 3.13)
  * jukemirlib            -> stub (Jukebox feature extraction is not run; random features of the right shape are used)
  * p_tqdm                -> serial p_map
The generated motion of this setup must NOT be evaluated for quality.
Usage:  python setup_stubs.py /content/EDGE_repo
"""
import os, sys
repo = sys.argv[1] if len(sys.argv) > 1 else '/content/EDGE_repo'
os.makedirs(f'{repo}/pytorch3d', exist_ok=True)
open(f'{repo}/pytorch3d/__init__.py', 'w').write('')
open(f'{repo}/jukemirlib.py', 'w').write('def extract(*a, **k):\n    raise RuntimeError("stub")\n')
open(f'{repo}/p_tqdm.py', 'w').write(
    'from tqdm import tqdm\ndef p_map(fn, *iterables, **kw):\n    return [fn(*args) for args in tqdm(list(zip(*iterables)))]\n')
open(f'{repo}/pytorch3d/transforms.py', 'w').write(r'''
import torch
import torch.nn.functional as F

class RotateAxisAngle:
    def __init__(self, *a, **k): pass

def _sqrt_pos(x):
    return torch.where(x > 0, torch.sqrt(torch.clamp(x, min=0)), torch.zeros_like(x))

def _sinc_half(angles, half):
    small = angles.abs() < 1e-6
    safe = torch.where(small, torch.ones_like(angles), angles)
    return torch.where(small, 0.5 - angles * angles / 48, torch.sin(half) / safe)

def quaternion_multiply(a, b):
    aw, ax, ay, az = torch.unbind(a, -1); bw, bx, by, bz = torch.unbind(b, -1)
    return torch.stack((aw*bw - ax*bx - ay*by - az*bz, aw*bx + ax*bw + ay*bz - az*by,
                        aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw), -1)

def quaternion_invert(q):
    return q * q.new_tensor([1, -1, -1, -1])

def quaternion_apply(q, point):
    real = point.new_zeros(point.shape[:-1] + (1,))
    p = torch.cat((real, point), -1)
    return quaternion_multiply(quaternion_multiply(q, p), quaternion_invert(q))[..., 1:]

def axis_angle_to_quaternion(aa):
    angles = torch.norm(aa, p=2, dim=-1, keepdim=True); half = angles * 0.5
    return torch.cat([torch.cos(half), aa * _sinc_half(angles, half)], -1)

def quaternion_to_axis_angle(q):
    norms = torch.norm(q[..., 1:], p=2, dim=-1, keepdim=True)
    half = torch.atan2(norms, q[..., :1]); angles = 2 * half
    return q[..., 1:] / _sinc_half(angles, half)

def quaternion_to_matrix(q):
    r, i, j, k = torch.unbind(q, -1); s = 2.0 / (q * q).sum(-1)
    o = torch.stack((1 - s*(j*j + k*k), s*(i*j - k*r), s*(i*k + j*r),
                     s*(i*j + k*r), 1 - s*(i*i + k*k), s*(j*k - i*r),
                     s*(i*k - j*r), s*(j*k + i*r), 1 - s*(i*i + j*j)), -1)
    return o.reshape(q.shape[:-1] + (3, 3))

def axis_angle_to_matrix(aa):
    return quaternion_to_matrix(axis_angle_to_quaternion(aa))

def matrix_to_quaternion(m):
    batch = m.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(m.reshape(batch + (9,)), -1)
    qa = _sqrt_pos(torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
                                1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1))
    cand = torch.stack([
        torch.stack([qa[..., 0]**2, m21 - m12, m02 - m20, m10 - m01], -1),
        torch.stack([m21 - m12, qa[..., 1]**2, m10 + m01, m02 + m20], -1),
        torch.stack([m02 - m20, m10 + m01, qa[..., 2]**2, m12 + m21], -1),
        torch.stack([m10 - m01, m20 + m02, m21 + m12, qa[..., 3]**2], -1)], -2)
    flr = torch.tensor(0.1, dtype=qa.dtype, device=qa.device)
    cand = cand / (2.0 * qa[..., None].max(flr))
    out = cand[F.one_hot(qa.argmax(-1), num_classes=4) > 0.5, :].reshape(batch + (4,))
    return torch.where(out[..., :1] < 0, -out, out)

def matrix_to_axis_angle(m):
    return quaternion_to_axis_angle(matrix_to_quaternion(m))

def rotation_6d_to_matrix(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-2)

def matrix_to_rotation_6d(m):
    return m[..., :2, :].clone().reshape(m.size()[:-2] + (6,))

def __getattr__(name):
    def _missing(*a, **k): raise NotImplementedError("pytorch3d stub: " + name)
    return _missing
''')
print('stubs written to', repo)
