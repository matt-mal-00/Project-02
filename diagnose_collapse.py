"""
diagnose_collapse.py - motion-amplitude diagnostic reported in Section 3.3 of the manuscript.

Compares mean frame-to-frame velocity and mean temporal standard deviation of generated motion
with ground truth on the first N hip-hop (LH, MH) test sequences (first 4-second window each).

  MSE-only LoRA r=8 (10,000 steps):  checkpoints pretrain.pt + lora.pt          (tag '')
  Eq. (2)   LoRA r=8 (10,000 steps):  checkpoints pretrain_v2.pt + lora_v2.pt    (tag '_v2')

Usage:  python diagnose_collapse.py --n 30
Output: diagnostics.json in --out_dir and a printed table.
Expected (manuscript, n = 30): velocity 0.078 / 0.402 and temporal std 0.0094 / 0.119 (MSE-only);
                               velocity 0.029 / 0.402 and temporal std 0.082 / 0.119 (Eq. 2).
"""
import argparse, json, os
import numpy as np, torch
import fixed_pipeline as fp


def run(tag, rank, n):
    fp.TAG = fp.PRETAG = tag
    fp.CFG['lora_r'], fp.CFG['lora_alpha'] = rank, 2 * rank
    ids = [i for i in fp.read_ids('test') if fp.genre(i) in fp.CFG['target_genres']][:n]
    cache = fp.Cache(ids)
    model = fp.load_model('lora')
    vg, vr, sg, sr = [], [], [], []
    with torch.no_grad():
        for sid in cache.ids:
            mel, gt, _ = fp.window(cache, sid, 0)
            y = model(torch.from_numpy(mel)[None].to(fp.dev))[0].float().cpu().numpy()
            vg.append(fp.vel(y).mean()); vr.append(fp.vel(gt).mean())
            sg.append(y.std(0).mean());  sr.append(gt.std(0).mean())
    r = dict(n=len(cache.ids),
             velocity_generated=float(np.mean(vg)), velocity_ground_truth=float(np.mean(vr)),
             temporal_std_generated=float(np.mean(sg)), temporal_std_ground_truth=float(np.mean(sr)))
    r['velocity_ratio'] = r['velocity_generated'] / r['velocity_ground_truth']
    r['temporal_std_ratio'] = r['temporal_std_generated'] / r['temporal_std_ground_truth']
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--data_root', default=fp.CFG['data_root'])
    ap.add_argument('--out_dir', default=fp.CFG['out_dir'])
    a = ap.parse_args()
    fp.CFG['data_root'], fp.CFG['out_dir'] = a.data_root, a.out_dir
    fp.seed_all(fp.CFG['seed'])
    res = {'MSE-only LoRA': run('', a.rank, a.n), 'Eq2 LoRA': run('_v2', a.rank, a.n)}
    print(f"{'model':16s} {'vel gen':>9s} {'vel gt':>8s} {'ratio':>7s} | {'std gen':>9s} {'std gt':>8s} {'ratio':>7s}")
    for k, r in res.items():
        print(f"{k:16s} {r['velocity_generated']:9.4f} {r['velocity_ground_truth']:8.4f} {r['velocity_ratio']:7.1%} | "
              f"{r['temporal_std_generated']:9.4f} {r['temporal_std_ground_truth']:8.4f} {r['temporal_std_ratio']:7.1%}")
    json.dump(res, open(os.path.join(a.out_dir, 'diagnostics.json'), 'w'), indent=2)
