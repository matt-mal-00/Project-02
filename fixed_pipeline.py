"""
fixed_pipeline.py - revision pipeline for the J-TIT LoRA choreography paper.

Usage (Colab, after dataset restore in /content/EDGE/edge_aistpp):
    python fixed_pipeline.py pretrain --steps 5000   # stage 1: full training on NON-target genres
    python fixed_pipeline.py lora     --steps 10000  # stage 2: LoRA on target genres (hip-hop: LH, MH)
    python fixed_pipeline.py eval                    # BAS/FID/PFC + controls + latency + VRAM

What this fixes versus the submitted version:
  * Real, documented pre-training source (stage 1) -> answers R1 "pre-trained backbone".
  * LoRA only on FFN (linear1/linear2); everything else frozen -> consistent terminology.
  * Audio-only conditioning (no motion input) -> no train/inference mismatch (R2 "P_init").
  * Audio/motion windows are time-aligned during training (previous crop was misaligned).
  * Mel: n_fft=1024, hop=533 (16000/533 ~ 30 fps), matching the manuscript text.
  * Full state_dict saved/loaded strictly (previous inference silently used random weights).
  * 6 GB cap enforced with torch.cuda.set_per_process_memory_fraction; peak VRAM measured.
  * Inference latency measured; BAS reported with controls (GT, shuffled audio, noise).
  * FID / PFC are PROXY metrics here and are reported next to ground-truth reference values.
"""
import os, sys, json, time, math, pickle, argparse, random
import numpy as np
import torch, torch.nn as nn
import librosa
from scipy import linalg
from scipy.signal import find_peaks, argrelextrema
from scipy.ndimage import gaussian_filter1d
from torch.utils.data import Dataset, DataLoader
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

CFG = dict(
    data_root='/content/EDGE/edge_aistpp',
    out_dir='/content/drive/MyDrive/AI_Choreography/revision',
    d_model=512, n_heads=8, ff=2048, layers=4,
    frames=120, fps=30, sr=16000, n_mels=80, n_fft=1024, hop=533,
    vram_gb=6.0, seed=42,
    target_genres=('LH', 'MH'),          # LA-style hip-hop, Middle hip-hop
    lora_r=8, lora_alpha=16, lora_dropout=0.05,
    bs=2, accum=8, wd=0.01, warmup=500, clip=1.0,
)
# IMPORTANT: in eval()+no_grad(), nn.TransformerEncoderLayer uses a fused "fast path" that reads
# linear1/linear2 weights directly and therefore SKIPS the LoRA branch. Disable it so that
# evaluation actually uses the adapters (training mode is unaffected).
try:
    torch.backends.mha.set_fastpath_enabled(False)
except Exception:
    pass
FR, FPS, SR = CFG['frames'], CFG['fps'], CFG['sr']
WIN = int(FR / FPS * SR)                 # 64000 samples = 4 s
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def cap_vram():
    if dev.type == 'cuda':
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, CFG['vram_gb'] / total))
        torch.cuda.reset_peak_memory_stats()
        print(f"VRAM cap: {CFG['vram_gb']} GB of {total:.1f} GB")


def genre(sid):
    return sid[1:3]


def read_ids(split):
    with open(os.path.join(CFG['data_root'], 'splits', f'pose_{split}.txt')) as f:
        return [l.strip() for l in f if l.strip()]


# ------------------------------------------------------------------ data
class Cache:
    """Loads poses + 16 kHz audio once. Prints frames/second ratio so the FPS can be verified."""
    def __init__(self, ids):
        self.poses, self.wav = {}, {}
        ratios, missing = [], 0
        for sid in tqdm(ids, desc='caching'):
            try:
                with open(os.path.join(CFG['data_root'], 'motions', sid + '.pkl'), 'rb') as f:
                    d = pickle.load(f, encoding='latin1')
                p = d.get('smpl_poses', d.get('poses')) if isinstance(d, dict) else d
                p = np.asarray(p, dtype=np.float32)
                w, _ = librosa.load(os.path.join(CFG['data_root'], 'wavs', sid + '.wav'), sr=SR)
            except FileNotFoundError:
                missing += 1
                continue
            ratio = len(p) / (len(w) / SR)
            stride = 2 if ratio > 45 else 1      # raw AIST++ SMPL is 60 FPS
            ratios.append(ratio)
            p = p[::stride]
            if len(p) < FR:
                continue
            self.poses[sid], self.wav[sid] = p, w.astype(np.float16)
        self.ids = list(self.poses)
        if missing:
            print(f"WARNING: {missing}/{len(ids)} sequences skipped (motion or wav file not found under "
                  f"{CFG['data_root']}/motions and /wavs)")
        if ids and not self.ids:
            raise FileNotFoundError(f"No motion/audio file could be read for any of the {len(ids)} requested sequences. "
                                    f"Check that {CFG['data_root']}/motions and {CFG['data_root']}/wavs exist.")
        if ratios:
            print(f"motion frames per audio-second (first 5): {np.round(ratios[:5], 1)} "
                  f"-> stride {'2 (60->30 FPS)' if np.median(ratios) > 45 else '1 (already 30 FPS)'}")


def mel_of(wav):
    m = librosa.feature.melspectrogram(y=wav.astype(np.float32), sr=SR, n_fft=CFG['n_fft'],
                                       hop_length=CFG['hop'], n_mels=CFG['n_mels'])
    m = librosa.power_to_db(m)
    m = (m - m.mean()) / (m.std() + 1e-5)
    if m.shape[1] < FR:
        m = np.pad(m, ((0, 0), (0, FR - m.shape[1])), mode='edge')
    return m[:, :FR].astype(np.float32)


def window(cache, sid, st):
    p = cache.poses[sid][st:st + FR]
    a0 = int(st / FPS * SR)
    w = cache.wav[sid][a0:a0 + WIN]
    if len(w) < WIN:
        w = np.pad(w, (0, WIN - len(w)))
    return mel_of(w), p, w.astype(np.float32)


class DS(Dataset):
    def __init__(self, cache):
        self.c = cache
    def __len__(self):
        return len(self.c.ids)
    def __getitem__(self, i):
        sid = self.c.ids[i]
        st = np.random.randint(0, len(self.c.poses[sid]) - FR + 1)
        mel, p, _ = window(self.c, sid, st)       # audio window is aligned with the motion window
        return torch.from_numpy(mel), torch.from_numpy(p)


# ------------------------------------------------------------------ model
class Net(nn.Module):
    """Audio-only 4-layer Transformer encoder: log-mel -> SMPL axis-angle (72-d)."""
    def __init__(self, c=CFG):
        super().__init__()
        enc = nn.TransformerEncoderLayer(c['d_model'], c['n_heads'], c['ff'], dropout=0.1, batch_first=True)
        self.backbone = nn.TransformerEncoder(enc, c['layers'], enable_nested_tensor=False)
        self.audio_proj = nn.Linear(c['n_mels'], c['d_model'])
        self.out = nn.Linear(c['d_model'], 72)
        pos = torch.arange(512).unsqueeze(1)
        div = torch.exp(torch.arange(0, c['d_model'], 2) * (-math.log(10000.0) / c['d_model']))
        pe = torch.zeros(512, c['d_model']); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, mel):                       # mel: [B, n_mels, T]
        x = self.audio_proj(mel.transpose(1, 2))
        x = x + self.pe[: x.size(1)]
        return self.out(self.backbone(x))


def lora_wrap(m):
    cfg = LoraConfig(r=CFG['lora_r'], lora_alpha=CFG['lora_alpha'], lora_dropout=CFG['lora_dropout'],
                     target_modules=['linear1', 'linear2'], bias='none')
    return get_peft_model(m, cfg)                 # freezes every non-LoRA parameter


def count(m):
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in m.parameters())
    return tr, tot


TAG, PRETAG, VEL_W, STD_W = '', '', 1.0, 1.0


def recon_loss(pred, mot):
    """Pose MSE + velocity MSE + temporal-std matching (each normalised by target scale).
    The last two terms counter the regression-to-the-mean collapse (near-static output)."""
    mse = nn.functional.mse_loss
    dp, dm = pred[:, 1:] - pred[:, :-1], mot[:, 1:] - mot[:, :-1]
    l_pose = mse(pred, mot) / (mot.var() + 1e-6)
    l_vel = mse(dp, dm) / (dm.var() + 1e-8)
    l_std = mse(pred.std(1), mot.std(1)) / (mot.std(1).pow(2).mean() + 1e-8)
    return l_pose + VEL_W * l_vel + STD_W * l_std


def ckpt(name):
    os.makedirs(CFG['out_dir'], exist_ok=True)
    return os.path.join(CFG['out_dir'], name)


def load_model(kind):
    m = Net()
    if kind == 'zeroshot':                        # pre-trained, no LoRA
        m.load_state_dict(torch.load(ckpt(f'pretrain{PRETAG}.pt'), map_location='cpu'), strict=True)
    elif kind == 'lora':
        m.load_state_dict(torch.load(ckpt(f'pretrain{PRETAG}.pt'), map_location='cpu'), strict=True)
        m = lora_wrap(m)
        m.load_state_dict(torch.load(ckpt(f'lora{TAG}.pt'), map_location='cpu'), strict=True)
    return m.to(dev).eval()


# ------------------------------------------------------------------ training
def train(stage, steps, lr):
    seed_all(CFG['seed']); cap_vram()
    tg = CFG['target_genres']
    all_tr, all_va = read_ids('train'), read_ids('val')
    if stage == 'pretrain':
        tr_ids = [i for i in all_tr if genre(i) not in tg]
        va_ids = [i for i in all_va if genre(i) not in tg]
        model = Net().to(dev)
    else:
        tr_ids = [i for i in all_tr if genre(i) in tg]
        va_ids = [i for i in all_va if genre(i) in tg]
        model = Net(); model.load_state_dict(torch.load(ckpt(f'pretrain{PRETAG}.pt'), map_location='cpu'), strict=True)
        model = lora_wrap(model).to(dev)
    tr_c, va_c = Cache(tr_ids), Cache(va_ids)
    trainable, total = count(model)
    print(f"[{stage}] train windows-source: {len(tr_c.ids)} seqs, val: {len(va_c.ids)} seqs")
    print(f"[{stage}] trainable {trainable:,} / {total:,} = {100 * trainable / total:.2f}%")

    dl = DataLoader(DS(tr_c), batch_size=CFG['bs'], shuffle=True, drop_last=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=CFG['wd'])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / CFG['warmup']) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    mse = nn.MSELoss()

    def batches():
        while True:
            for b in dl:
                yield b
    it, t0, log = batches(), time.time(), []
    for step in range(1, steps + 1):
        model.train(); tot_loss = 0.0
        for _ in range(CFG['accum']):
            mel, mot = [t.to(dev) for t in next(it)]
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
                loss = recon_loss(model(mel).float(), mot) / CFG['accum']
            scaler.scale(loss).backward(); tot_loss += loss.item()
        scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, CFG['clip'])
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        if step % 100 == 0:
            msg = f"step {step}/{steps} train_loss {tot_loss:.4f}"
            if step % 1000 == 0 and va_c.ids:
                model.eval(); vl = []
                with torch.no_grad():
                    for sid in va_c.ids[:40]:
                        mel, p, _ = window(va_c, sid, 0)
                        vl.append(mse(model(torch.from_numpy(mel)[None].to(dev)).float(),
                                      torch.from_numpy(p)[None].to(dev)).item())
                msg += f" val_loss {np.mean(vl):.4f}"
            print(msg); log.append(msg)
    elapsed = time.time() - t0
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt(f'pretrain{TAG}.pt' if stage == 'pretrain' else f'lora{TAG}.pt'))
    peak = torch.cuda.max_memory_allocated() / 1e9 if dev.type == 'cuda' else float('nan')
    info = dict(stage=stage, steps=steps, minutes=elapsed / 60, peak_vram_gb=peak,
                trainable=trainable, total=total, trainable_pct=100 * trainable / total,
                n_train_seqs=len(tr_c.ids))
    json.dump(info, open(ckpt(f'{stage}{TAG}_info.json'), 'w'), indent=2)
    print(json.dumps(info, indent=2))


# ------------------------------------------------------------------ metrics
def beats_of(w):
    _, b = librosa.beat.beat_track(y=w, sr=SR)
    return librosa.frames_to_time(b, sr=SR)


def vel(p):
    return np.linalg.norm(np.diff(p, axis=0), axis=1)


def bas_peak(bt, p):
    """Original (submitted) definition: distance from beats to velocity peaks."""
    v = vel(p); v = (v - v.mean()) / (v.std() + 1e-8)
    pk, _ = find_peaks(v, distance=FPS // 4)
    bi = (bt * FPS).astype(int); bi = bi[bi < len(v)]
    if len(pk) == 0 or len(bi) == 0:
        return 0.0
    d = np.abs(pk[None, :] - bi[:, None]).min(1)
    return max(0.0, 1 - d.mean() / (FPS / 2))


def bas_std(bt, p, sigma=3.0):
    """Bailando-style BAS: kinematic beats = local minima of smoothed velocity."""
    v = gaussian_filter1d(vel(p), 5)
    kb = argrelextrema(v, np.less)[0]
    bi = (bt * FPS).astype(int); bi = bi[bi < len(v)]
    if len(kb) == 0 or len(bi) == 0:
        return 0.0
    d = np.abs(kb[None, :] - bi[:, None]).min(1)
    return float(np.mean(np.exp(-d ** 2 / (2 * sigma ** 2))))


def pfc_proxy(p, thr=0.05):
    """Proxy: share of frames where ankle (joints 7, 8) rotation velocity < thr. NOT the EDGE PFC."""
    l = np.linalg.norm(np.diff(p[:, 21:24], axis=0), axis=1)
    r = np.linalg.norm(np.diff(p[:, 24:27], axis=0), axis=1)
    return float((np.mean(l < thr) + np.mean(r < thr)) / 2)


def feat(p):
    a = np.linalg.norm(np.diff(p.reshape(-1, 24, 3), axis=0), axis=2)      # [T-1, 24]
    s = p.reshape(-1, 24, 3).std(0).mean(1)                                 # [24]
    return np.concatenate([a.mean(0), a.std(0), s])


def fid(a, b, eps=1e-6):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1 = np.cov(a, rowvar=False) + eps * np.eye(a.shape[1]); s2 = np.cov(b, rowvar=False) + eps * np.eye(b.shape[1])
    cm, _ = linalg.sqrtm(s1 @ s2, disp=False); cm = cm.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(cm))


@torch.no_grad()
def evaluate():
    seed_all(CFG['seed']); cap_vram()
    ids = [i for i in read_ids('test') if genre(i) in CFG['target_genres']]
    c = Cache(ids); ids = c.ids
    print(f"test sequences (target genres {CFG['target_genres']}): {len(ids)}")
    W = {sid: window(c, sid, 0) for sid in ids}                          # mel, gt poses, wav
    BT = {sid: beats_of(W[sid][2]) for sid in ids}
    rng = np.random.RandomState(CFG['seed'])
    res = {}

    def summarize(name, P, bt_override=None):
        bt = bt_override or BT
        res[name] = dict(
            BAS_std=float(np.mean([bas_std(bt[s], P[s]) for s in ids])),
            BAS_peak=float(np.mean([bas_peak(bt[s], P[s]) for s in ids])),
            PFC_proxy=float(np.mean([pfc_proxy(P[s]) for s in ids])))
        return res[name]

    gt = {s: W[s][1] for s in ids}
    summarize('ground_truth', gt)
    shuffled_bt = {ids[i]: BT[ids[(i + 1) % len(ids)]] for i in range(len(ids))}
    summarize('gt_vs_wrong_audio', gt, shuffled_bt)
    noise = {s: rng.randn(FR, 72).astype(np.float32) * 0.1 for s in ids}
    summarize('white_noise', noise)
    real_f = np.stack([feat(gt[s]) for s in ids])
    h = len(ids) // 2
    res['FID_proxy_gt_split_floor'] = fid(real_f[:h], real_f[h:])
    res['FID_proxy_noise'] = fid(real_f, np.stack([feat(noise[s]) for s in ids]))

    for kind in ['zeroshot', 'lora']:
        m = load_model(kind)
        torch.cuda.reset_peak_memory_stats() if dev.type == 'cuda' else None
        gen, lat = {}, []
        x0 = torch.from_numpy(W[ids[0]][0])[None].to(dev)
        for _ in range(10):
            m(x0)                                                       # warm-up
        for s in ids:
            x = torch.from_numpy(W[s][0])[None].to(dev)
            if dev.type == 'cuda': torch.cuda.synchronize()
            t = time.perf_counter(); y = m(x)
            if dev.type == 'cuda': torch.cuda.synchronize()
            lat.append(time.perf_counter() - t)
            gen[s] = y[0].float().cpu().numpy()
        r = summarize(kind, gen)
        r['FID_proxy'] = fid(real_f, np.stack([feat(gen[s]) for s in ids]))
        r['latency_s_per_4s_sequence_mean'] = float(np.mean(lat))
        r['latency_s_std'] = float(np.std(lat))
        r['peak_vram_gb_inference'] = torch.cuda.max_memory_allocated() / 1e9 if dev.type == 'cuda' else None
        r['BAS_std_wrong_audio_control'] = float(np.mean([bas_std(shuffled_bt[s], gen[s]) for s in ids]))
        r['pairs'] = len(ids)
        del m
    json.dump(res, open(ckpt(f'results{TAG}.json'), 'w'), indent=2)
    print(json.dumps(res, indent=2))
    print("\nInterpretation guide: a model only 'synchronizes' if BAS_std(lora) clearly beats "
          "BAS_std_wrong_audio_control and white_noise. PFC_proxy/FID_proxy are only meaningful next to "
          "ground_truth / split-floor reference values.")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['pretrain', 'lora', 'eval'])
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--tag', default='')         # suffix for output files, e.g. _r4
    ap.add_argument('--pre_tag', default=None)   # which pretrain checkpoint LoRA starts from
    ap.add_argument('--vel_w', type=float, default=1.0)
    ap.add_argument('--std_w', type=float, default=1.0)
    a = ap.parse_args()
    TAG, VEL_W, STD_W = a.tag, a.vel_w, a.std_w
    PRETAG = a.pre_tag if a.pre_tag is not None else a.tag
    CFG['lora_r'], CFG['lora_alpha'] = a.rank, 2 * a.rank
    if a.stage == 'pretrain':
        train('pretrain', a.steps or 5000, a.lr or 2e-4)
    elif a.stage == 'lora':
        train('lora', a.steps or 10000, a.lr or 1e-4)
    else:
        evaluate()
