"""
time_edge2.py - times diffusion sampling of the official EDGE checkpoint (Jukebox-conditioned configuration,
49,464,471 parameters, 50 denoising steps) for one 5-second sequence at batch size 1 on a CUDA GPU.
Conditioning features are random tensors of the correct shape (1 x 150 x 4800): only sampling cost is measured.
The stopwatch stops when EDGE reaches skeleton_render, so rendering and file writing are excluded.
Run from inside the EDGE clone:   cd /content/EDGE_repo && python /path/to/time_edge2.py
Reported in the manuscript: mean of runs 2-6 = 2.2557 s and 2.2022 s in two sessions, peak allocated 0.414 GB.
"""
import os, sys, time, importlib
import numpy as np, soundfile as sf, torch
sys.path.insert(0, os.getcwd())
os.environ["WANDB_MODE"] = "disabled"
assert torch.cuda.is_available(), "a CUDA GPU is required (timings on CPU are not comparable)"
print("GPU:", torch.cuda.get_device_name(0))
sf.write("clip.wav", np.zeros(16000 * 5, dtype="float32"), 16000)      # placeholder read by skeleton_render
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**{"weights_only": False}, **k})
from EDGE import EDGE

MD = importlib.import_module("model.diffusion")
marks = []
_orig = MD.skeleton_render
def wrapped(*a, **k):
    torch.cuda.synchronize(); marks.append(time.perf_counter())
    return _orig(*a, **k)
MD.skeleton_render = wrapped

CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/checkpoint.pt"
edge = EDGE("jukebox", CKPT)
dev = edge.accelerator.device
cond = torch.randn(1, 150, 4800, device=dev)
out = "/content/edge_out"; os.makedirs(out, exist_ok=True)
times = []
torch.cuda.reset_peak_memory_stats()
for _ in range(6):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    edge.render_sample((None, cond, ["clip"]), "test", "/content/edge_render", render_count=1, fk_out=out, render=False)
    times.append(marks[-1] - t0)
print("EDGE_RUNS_SECONDS", [round(x, 4) for x in times])
print("EDGE_MEAN_EXCL_FIRST", round(sum(times[1:]) / 5, 4))
print("EDGE_PEAK_ALLOC_GB", round(torch.cuda.max_memory_allocated() / 1e9, 3))
