# LoRA adaptation of a lightweight audio-to-dance Transformer on consumer-grade hardware

Code, result files and figure scripts for the J-TIT manuscript (Paper ID 520) *Parameter-Efficient LoRA Adaptation of a
Lightweight Audio-to-Dance Transformer on Consumer-Grade Hardware: A Controlled Evaluation*.

The study trains a 4-layer audio-only Transformer encoder (12.69 M parameters) on eight AIST++ genres, adapts it to two
hip-hop genres (LH, MH) with LoRA (rank 4, 8, 16; feed-forward layers only), and evaluates it with **proxy metrics next to
explicit controls** (ground truth, mismatched audio, white noise). **Read the limitations below before reusing any number.**

## Repository layout

| File | Purpose |
|---|---|
| `fixed_pipeline.py` | Pre-training, LoRA adaptation and evaluation (`pretrain`, `lora`, `eval`) |
| `diagnose_collapse.py` | Motion-amplitude diagnostic (Section 3.3) |
| `make_figure1_metrics.py` | Figure 1 (BAS with controls, FID proxy) from the result files |
| `make_figure2_skeleton.py` | Figure 2 (forward-kinematics skeletons, ground truth vs LoRA) |
| `edge_timing/` | Latency measurement of the official EDGE checkpoint (Section 3.1, Table 1) |
| `results/` | `results*.json` and `*_info.json` used in the manuscript |
| `splits/` | `pose_train.txt`, `pose_val.txt`, `pose_test.txt` (one AIST++ sequence id per line; 868 / 70 / 470) |

The scripts of the first submission (`train_lora_full_resumable.py`, `evaluate_metrics.py`) are **deprecated**: they did not
load the adapters at inference and their results were withdrawn. Do not use them.

## Requirements

Python 3.10+ (tested on Google Colab, Python 3.13), a CUDA GPU (Tesla T4, 15.6 GB), and
`torch`, `peft`, `librosa`, `scipy`, `numpy`, `tqdm`, `matplotlib`, `soundfile`.

```
pip install peft librosa scipy tqdm matplotlib soundfile
```

If `peft` refuses to load with an error about the `torchao` version (seen on recent Colab images), run
`pip uninstall -y torchao` and restart the session.

## Data

* **AIST++ in EDGE format** (`edge_aistpp`: `motions/*.pkl`, `wavs/*.wav`): use the official EDGE data release and place it under
  `/content/EDGE/edge_aistpp` (or edit `CFG['data_root']` in `fixed_pipeline.py`). The SMPL motion is 60 FPS and is
  downsampled to 30 FPS by the code (it prints the detected frames-per-second ratio).
* Splits go to `<data_root>/splits/pose_{train,val,test}.txt`. Genre is read from characters 2–3 of the sequence id.
* The **SMPL model files are not included** (license, https://smpl.is.tue.mpg.de); they are only needed for Figure 2.

## Reproducing the experiments

```
python fixed_pipeline.py pretrain --steps 5000   --tag _v2                    # Eq. (2) loss, 8 non-target genres
python fixed_pipeline.py lora     --steps 10000  --tag _v2                    # LoRA r = 8
python fixed_pipeline.py eval                    --tag _v2

# rank ablation (equal 3,000 steps), starting from the same pre-trained model
for r in 4 8 16; do
  python fixed_pipeline.py lora --steps 3000 --rank $r --tag _v2_r$r --pre_tag _v2
  python fixed_pipeline.py eval              --rank $r --tag _v2_r$r --pre_tag _v2
done
```

The manuscript's `r = 8, 3,000 steps` row uses the tag `_v2_r8s`. The MSE-only models in Tables 1 and 2 (default tag `''`) were trained with the earlier revision of the script, which used a plain
MSE loss before the velocity and variation terms were added. `--vel_w 0 --std_w 0` reproduces the same objective only up to a
scale factor (the pose term is now divided by the target variance), so a re-run will not be bit-identical to those checkpoints. Seed 42; all runs are single-seed.
Outputs (`pretrain*.pt`, `lora*.pt`, `*_info.json`, `results*.json`) are written to `CFG['out_dir']`.

Memory is capped with `torch.cuda.set_per_process_memory_fraction(6 / total GB)` and measured with
`torch.cuda.max_memory_allocated()`. The cap bounds memory only; it does not reproduce RTX 4050 throughput.

## Mapping to the manuscript

| Manuscript item | Source |
|---|---|
| Table 1 (resources) | `pretrain_v2_info.json`, `lora_v2_info.json`, `lora_v2_r{4,8s,16}_info.json`, `latency_s_*` and `peak_vram_gb_inference` in `results_v2*.json`; EDGE row from `edge_timing/` |
| Table 2 (metrics) | MSE-only rows: `results.json`; Eq. (2) rows: `results_v2.json` (10,000 steps), `results_v2_r4.json`, `results_v2_r8s.json`, `results_v2_r16.json` |
| Figure 1 | `python make_figure1_metrics.py --results_dir results` |
| Figure 2 | `python make_figure2_skeleton.py --smpl <SMPL neutral .pkl> --tag _v2` |
| Section 3.3 amplitude numbers | `python diagnose_collapse.py --n 30` |

## EDGE latency measurement (`edge_timing/`)

```
git clone https://github.com/Stanford-TML/EDGE.git /content/EDGE_repo
python edge_timing/setup_stubs.py /content/EDGE_repo        # stand-ins so EDGE imports on Python 3.13
# download the official EDGE checkpoint to /content/EDGE_repo/checkpoints/checkpoint.pt
cd /content/EDGE_repo && python /path/to/edge_timing/time_edge2.py
```

Limitations of this measurement: diffusion sampling only (50 steps, batch 1, 5-second sequence); random conditioning
features of the correct shape, so Jukebox feature extraction is not timed; rendering and file writing excluded; rotation
conversions use a PyTorch re-implementation in place of `pytorch3d`. The generated motion is meaningless and must not be
evaluated. It is a cost comparison, not a quality comparison.

## Limitations (also stated in the manuscript)

* All metrics are **proxies computed from axis-angle rotations**; they are not comparable with published values of other systems.
* The BAS protocol (4-second windows) does **not** separate real from mismatched audio (ground truth 0.224 vs 0.243); the
  PFC proxy is saturated at 1.0 for ground truth and every model; the FID proxy is a 72-dimensional feature distance.
* 94 test sequences, one 4-second window each, one seed, no confidence intervals.
* The model is a deterministic regressor, not a generative model; generated velocity is about 7% of ground truth.
* LoRA at rank 4, 8 and 16 gave no measurable gain over the pre-trained model.

## License notes

AIST++ and SMPL are distributed under their own licenses and are not redistributed here. The EDGE code and checkpoint are
used only for the timing reference.
