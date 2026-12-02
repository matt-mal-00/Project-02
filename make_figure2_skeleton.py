"""
make_figure2_skeleton.py - Figure 2 of the manuscript: forward-kinematics skeletons (SMPL joint positions)
of ground truth (top row) and the LoRA model (bottom row) at frames 0, 30, 60, 90 for the same audio.

SMPL model file (basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl, from https://smpl.is.tue.mpg.de) is NOT included
(license). The pickle is read without chumpy; only numpy and scipy are needed for forward kinematics.
Root orientation is set to zero (--keep_root_rot to keep it). Blue = left limbs, red = right, black = trunk.

Usage:  python make_figure2_skeleton.py --smpl /path/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl --tag _v2 --index 0
"""
import argparse, pickle
import numpy as np, torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
import fixed_pipeline as fp

ap = argparse.ArgumentParser()
ap.add_argument('--smpl', required=True)
ap.add_argument('--tag', default='_v2'); ap.add_argument('--rank', type=int, default=8)
ap.add_argument('--index', type=int, default=0, help='index in the hip-hop test list')
ap.add_argument('--keep_root_rot', action='store_true')
ap.add_argument('--data_root', default=fp.CFG['data_root']); ap.add_argument('--out_dir', default=fp.CFG['out_dir'])
ap.add_argument('--out', default='fig2_skeleton.png')
a = ap.parse_args()
fp.CFG['data_root'], fp.CFG['out_dir'] = a.data_root, a.out_dir
fp.CFG['lora_r'], fp.CFG['lora_alpha'] = a.rank, 2 * a.rank
fp.TAG = fp.PRETAG = a.tag
FRAMES = [0, 30, 60, 90]

# 1) motion: ground truth window and LoRA output on the same audio
ids = [i for i in fp.read_ids('test') if fp.genre(i) in fp.CFG['target_genres']]
sid = ids[a.index]; print('sequence:', sid)
cache = fp.Cache([sid]); mel, gt, _ = fp.window(cache, sid, 0)
model = fp.load_model('lora')
with torch.no_grad():
    gen = model(torch.from_numpy(mel)[None].to(fp.dev))[0].float().cpu().numpy()

# 2) SMPL skeleton without chumpy
class _Stub:
    def __init__(self, *x, **k): pass
    def __setstate__(self, s): self.__dict__.update(s if isinstance(s, dict) else {'state': s})
class _Unpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        return _Stub if mod.startswith('chumpy') else super().find_class(mod, name)
def _arr(o):
    if hasattr(o, 'toarray'): return np.asarray(o.toarray())
    if hasattr(o, 'x'): return np.asarray(o.x)
    return np.asarray(o)
d = _Unpickler(open(a.smpl, 'rb'), encoding='latin1').load()
J0 = _arr(d['J_regressor']) @ _arr(d['v_template'])               # joints at zero shape, (24, 3)
par = _arr(d['kintree_table'])[0].astype(np.int64); par[0] = -1

def fk(poses):
    T = len(poses); P = poses.reshape(T, 24, 3).copy()
    if not a.keep_root_rot: P[:, 0] = 0
    R = Rot.from_rotvec(P.reshape(-1, 3)).as_matrix().reshape(T, 24, 3, 3)
    G = np.zeros((T, 24, 4, 4))
    for j in range(24):
        L = np.tile(np.eye(4), (T, 1, 1)); L[:, :3, :3] = R[:, j]
        L[:, :3, 3] = J0[j] if par[j] < 0 else J0[j] - J0[par[j]]
        G[:, j] = L if par[j] < 0 else G[:, par[j]] @ L
    return G[:, :, :3, 3]                                          # (T, 24, 3), y up

# 3) plot
LEFT, RIGHT = {1, 4, 7, 10, 13, 16, 18, 20, 22}, {2, 5, 8, 11, 14, 17, 19, 21, 23}
col = lambda j: 'tab:blue' if j in LEFT else ('tab:red' if j in RIGHT else 'k')
rows = [('Ground truth', fk(gt)), ('LoRA (r=%d)' % a.rank, fk(gen))]
floor = min(r[1][:, :, 1].min() for r in rows)
fig = plt.figure(figsize=(16, 8))
for ri, (name, Jt) in enumerate(rows):
    for k, f in enumerate(FRAMES):
        ax = fig.add_subplot(2, 4, ri * 4 + k + 1, projection='3d'); P = Jt[f]
        for j in range(1, 24):
            p0, p1 = P[par[j]], P[j]
            ax.plot([p0[0], p1[0]], [p0[2], p1[2]], [p0[1], p1[1]], color=col(j), lw=2.2)
        for v in np.linspace(-1, 1, 9):
            ax.plot([v, v], [-1, 1], [floor, floor], c='lightgray', lw=.5)
            ax.plot([-1, 1], [v, v], [floor, floor], c='lightgray', lw=.5)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(floor, floor + 2)
        ax.view_init(elev=12, azim=-65)
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        ax.set_title(f'{name}, frame {f}', fontsize=10)
plt.savefig(a.out, dpi=300, bbox_inches='tight'); print('saved', a.out)
