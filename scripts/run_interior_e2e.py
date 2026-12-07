#!/usr/bin/env python3
"""Evidence-audited ANCHOR interior-keyframe E2E runner.

Uses a relocated CogVideoX image-latent slot at frame p (not the stock
first-frame I2V interface), symmetric schedule probes around an interior
gamma centre, separate probe/guard/held-out source sets, and LPIPS-Alex
as the guard's primary loss. The result is descriptive at this small n.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", type=Path, required=True, help="local CogVideoX-5B-I2V snapshot")
ap.add_argument("--refs", type=Path, required=True, help="directory containing named PNG references")
ap.add_argument("--dino-dir", default="facebook/dinov2-base", help="local DINOv2 snapshot path or cached model ID")
ap.add_argument("--hf-home", type=Path, help="optional local Hugging Face cache directory")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--probe-sources", nargs="+", default=["tier_c_01", "tier_c_02", "tier_c_03"])
ap.add_argument("--guard-sources", nargs="+", default=["tier_c_04", "tier_c_05", "tier_c_06"])
ap.add_argument("--heldout-sources", nargs="+", default=["tier_c_07", "tier_c_08"])
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--frames", type=int, default=49)
ap.add_argument("--p", type=int, default=24)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--width", type=int, default=720)
ap.add_argument("--m", type=int, default=4)
ap.add_argument("--eps", type=float, default=0.1)
ap.add_argument("--center", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--floor-seed", type=int, default=None)
ap.add_argument("--prompt", default="a high quality video of the scene")
ap.add_argument("--guidance", type=float, default=6.0)
ap.add_argument("--bootstrap", type=int, default=10000)
args = ap.parse_args()

MODEL = args.model.resolve()
REFS = args.refs.resolve()
OUT = args.out.resolve()
if (args.height, args.width) != (480, 720):
    ap.error("CogVideoX-5B-I2V requires the native 480x720 geometry for this pipeline")
if not (MODEL / "model_index.json").is_file():
    ap.error(f"model snapshot is missing model_index.json: {MODEL}")
for source in args.probe_sources + args.guard_sources + args.heldout_sources:
    if Path(source).name != source or not (REFS / f"{source}.png").is_file():
        ap.error(f"missing or invalid reference name {source!r} in {REFS}")
if args.hf_home:
    os.environ["HF_HOME"] = str(args.hf_home.resolve())
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from PIL import Image

torch.set_num_threads(4)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchor import interior_contract
from anchor.interior_contract import InteriorContract, symmetric_design
from anchor import classify_regime, guard_decision, ridge_operator, summarize_response
from anchor.candidates import logsnr_schedule, micro_skip, native_full
from anchor.metrics import LPIPSMetric, motion_magnitude, frame_leakage
from anchor.probe import early_alignment

from diffusers import CogVideoXImageToVideoPipeline
from transformers import AutoImageProcessor, AutoModel
import cv2

FLOOR_SEED = args.seed if args.floor_seed is None else args.floor_seed
T = args.steps
NFR = args.frames
P = args.p
OFF_IDX = [i for i in (0, 8, 16, 32, 40, 48) if i != P and i < NFR]
DEVICE = "cuda"
t_start = time.monotonic()
records = []
run_counter = 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def log(*items):
    print(f"[{time.monotonic()-t_start:8.1f}s]", *items, flush=True)


def save_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


def source_image(source_id: str) -> Image.Image:
    p = REFS / f"{source_id}.png"
    if not p.is_file():
        raise FileNotFoundError(p)
    return Image.open(p).convert("RGB").resize((args.width, args.height))


if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required for the CogVideoX E2E run")
OUT.mkdir(parents=True, exist_ok=False)

log("loading CogVideoX", MODEL)
pipe = CogVideoXImageToVideoPipeline.from_pretrained(
    str(MODEL), torch_dtype=torch.float16, local_files_only=True
)
pipe.enable_model_cpu_offload()
for method in ("enable_slicing", "enable_tiling"):
    if hasattr(pipe.vae, method):
        getattr(pipe.vae, method)()
pipe.set_progress_bar_config(disable=True)
contract = InteriorContract(pipe=pipe, p=P, frames=NFR, steps=T)
log("pipeline ready", "GPU", torch.cuda.get_device_name(0),
    "interior_slot", contract.slot, "latent_frames", contract.n,
    "temporal_factor", contract.factor)

log("loading DINOv2 and LPIPS on CPU")
dino = AutoModel.from_pretrained(
    args.dino_dir, local_files_only=True
).cpu().eval()
dino_proc = AutoImageProcessor.from_pretrained(
    args.dino_dir, local_files_only=True, use_fast=False
)
lpips_metric = LPIPSMetric(net="alex", device="cpu")


@torch.no_grad()
def dino_emb(frame: Image.Image) -> np.ndarray:
    batch = dino_proc(images=frame.convert("RGB"), return_tensors="pt")
    emb = dino(**batch).last_hidden_state[:, 0]
    emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb[0].float().cpu().numpy()


def feature_map(frames):
    target = dino_emb(frames[P])
    off = np.mean([dino_emb(frames[i]) for i in OFF_IDX], axis=0)
    return np.concatenate([target, off])


def save_sample_frames(run_id: str, frames):
    d = OUT / "frames" / run_id
    d.mkdir(parents=True, exist_ok=True)
    for i in sorted(set([0, 8, 16, P, 32, 40, 48])):
        if i < len(frames):
            frames[i].save(d / f"frame_{i:02d}.jpg", quality=92)


def generate(source_id: str, anchor: Image.Image, gamma: np.ndarray, seed: int, run_id: str):
    global run_counter
    g = np.asarray(gamma, dtype=float)
    if g.shape != (T,) or not np.isfinite(g).all() or (g < 0).any() or (g > 1).any():
        raise ValueError(f"invalid gamma for {run_id}")
    contract.begin(g)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    out = pipe(
        prompt=args.prompt,
        image=anchor,
        height=args.height,
        width=args.width,
        num_frames=NFR,
        num_inference_steps=T,
        guidance_scale=args.guidance,
        generator=torch.Generator(device="cpu").manual_seed(int(seed)),
    )
    torch.cuda.synchronize()
    contract.verify()
    frames = [f.convert("RGB") if isinstance(f, Image.Image) else Image.fromarray(np.asarray(f).astype(np.uint8)) for f in out.frames[0]]
    elapsed = time.monotonic() - t0
    arr = np.stack([np.asarray(f) for f in frames], axis=0)
    record = {
        "run_id": run_id,
        "source": source_id,
        "seed": int(seed),
        "seconds": elapsed,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "frame_shape": list(arr.shape),
        "frames_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        "gamma_sha256": hashlib.sha256(g.tobytes()).hexdigest(),
        "gamma_min": float(g.min()),
        "gamma_max": float(g.max()),
        "transformer_calls": int(contract.calls),
        "prepare_latents_calls": int(contract.prepares),
    }
    run_counter += 1
    records.append(record)
    save_sample_frames(run_id, frames)
    save_json(OUT / "progress.json", {"stage": "generation", "runs": records})
    del out, arr
    torch.cuda.empty_cache()
    log("generated", run_id, f"{elapsed:.1f}s", f"peak={record['peak_allocated_bytes']/1e9:.2f}GB")
    return frames, record


def evaluate(anchor: Image.Image, frames):
    frame = frames[P]
    lp = lpips_metric(np.asarray(anchor), np.asarray(frame))
    aemb = dino_emb(anchor)
    femb = dino_emb(frame)
    sim = float(np.dot(aemb, femb))
    flow = motion_magnitude([np.asarray(frames[i].convert("L")) for i in range(len(frames))])
    leak = frame_leakage(np.asarray(anchor), [np.asarray(f) for f in frames], P)
    return {
        "anchor_lpips": float(lp),
        "dino_cosine": sim,
        "motion_magnitude": float(flow),
        "frame_leakage": float(leak),
    }


def get_droppable_schedule():
    scheduler = pipe.scheduler
    try:
        scheduler.set_timesteps(T, device="cpu")
        ts = scheduler.timesteps.detach().cpu().long()
        alphas = scheduler.alphas_cumprod.detach().cpu()[ts].numpy()
        if alphas.shape != (T,) or not np.isfinite(alphas).all():
            raise ValueError("invalid scheduler alpha_bar")
        return logsnr_schedule(alphas, tau=-4.495, alpha=4.0), alphas
    except Exception as e:
        log("cannot construct frozen logSNR schedule from actual scheduler:", repr(e))
        return None, None


# Frozen source split: probe sources, independent target-domain guard sources,
# and held-out evaluation sources are disjoint.
all_sources = args.probe_sources + args.guard_sources + args.heldout_sources
if len(set(all_sources)) != len(all_sources):
    raise ValueError("probe, guard, and held-out source sets must be disjoint")
if min(len(args.probe_sources), len(args.guard_sources)) < 3:
    raise ValueError("probe and guard need at least three independent sources")

V, gamma_plus, gamma_minus = symmetric_design(
    T=T, m=args.m, eps=args.eps, center=args.center, seed=2027
)
if not np.allclose((gamma_plus - gamma_minus) / (2 * args.eps), V):
    raise AssertionError("probe schedules are not exactly symmetric")

probe_rows = []
sigma_floor_values = []
t_probe = time.monotonic()
for source_id in args.probe_sources:
    anchor = source_image(source_id)
    anchor_emb = dino_emb(anchor)
    zero = np.zeros(T, dtype=float)
    null_primary, _ = generate(source_id, anchor, zero, args.seed, f"{source_id}_null_primary_seed{args.seed}")
    null_repeat, _ = generate(source_id, anchor, zero, FLOOR_SEED, f"{source_id}_null_repeat_seed{FLOOR_SEED}")
    null_primary_emb = dino_emb(null_primary[P])
    null_repeat_emb = dino_emb(null_repeat[P])
    e0 = anchor_emb - null_primary_emb
    sigma_i = float(np.linalg.norm(null_primary_emb - null_repeat_emb) / np.sqrt(2.0))
    sigma_floor_values.append(sigma_i)

    cols = []
    for j in range(args.m):
        fp, _ = generate(source_id, anchor, gamma_plus[:, j], args.seed, f"{source_id}_probe{j:02d}_plus")
        fm, _ = generate(source_id, anchor, gamma_minus[:, j], args.seed, f"{source_id}_probe{j:02d}_minus")
        cols.append((feature_map(fp) - feature_map(fm)) / (2.0 * args.eps))
        del fp, fm
    Y = np.stack(cols, axis=1)
    G = ridge_operator(Y, V, eps=args.eps)
    G_target, G_off = G[:768], G[768:]
    summary = summarize_response(G_target, G_off)
    S = early_alignment(G_target, e0)
    row = {
        "source": source_id,
        "R": summary["R"],
        "U": summary["U"],
        "S": float(S),
        "sigma_null_seed_pair": sigma_i,
        "e0_norm": float(np.linalg.norm(e0)),
        "target_response_norm_mean": float(np.mean(summary["r"])),
        "offtarget_response_norm_mean": float(np.mean(summary["u"])),
    }
    probe_rows.append(row)
    log("probe source", source_id, f"R={row['R']:.6f}", f"U={row['U']:.6f}", f"S={row['S']:.6f}", f"sigma={sigma_i:.6f}")
    del null_primary, null_repeat

sigma_probe = float(np.sqrt(np.mean(np.square(sigma_floor_values))))
R_vals = np.array([r["R"] for r in probe_rows], dtype=float)
S_vals = np.array([r["S"] for r in probe_rows], dtype=float)
cls = classify_regime(
    R_vals, S_vals, sigma_probe=sigma_probe, level=0.95,
    B=args.bootstrap, seed=2027, min_sources=3
)
log("classification", cls.regime.value, cls.reason,
    f"R=[{cls.R_lo:.6g},{cls.R_hi:.6g}]",
    f"S=[{cls.S_lo:.6g},{cls.S_hi:.6g}]",
    f"h={cls.h:.6g}")

candidate = None
candidate_name = "abstain (Native-Full)"
alpha_bars = None
if cls.regime.value == "Persistent":
    candidate = micro_skip(T)
    candidate_name = "micro-skip K=1"
elif cls.regime.value == "Droppable":
    candidate, alpha_bars = get_droppable_schedule()
    if candidate is not None:
        candidate_name = "scheduler-derived logSNR sigmoid"
    else:
        candidate_name = "abstain (logSNR schedule unavailable)"

probe_record = {
    "m": args.m, "eps": args.eps, "center": args.center,
    "seed": args.seed, "floor_seed": FLOOR_SEED,
    "probe_sources": args.probe_sources,
    "guard_sources": args.guard_sources,
    "heldout_sources": args.heldout_sources,
    "V": V.tolist(),
    "gamma_plus": gamma_plus.tolist(),
    "gamma_minus": gamma_minus.tolist(),
    "per_source": probe_rows,
    "sigma_probe": sigma_probe,
    "noise_floor_definition": "RMS target-DINO embedding difference between duplicate same-anchor null-path runs with identical seed, divided by sqrt(2)",
    "regime": cls.regime.value,
    "R_lo": cls.R_lo, "R_hi": cls.R_hi,
    "S_lo": cls.S_lo, "S_hi": cls.S_hi,
    "h": cls.h, "reason": cls.reason,
    "seconds": time.monotonic() - t_probe,
}
save_json(OUT / "probe.json", probe_record)
save_json(OUT / "progress.json", {"stage": "probe_complete", "runs": records, "probe": probe_record})

guard_record = {"deploy": False, "reason": "no candidate proposed", "rows": []}
if candidate is not None:
    cand_losses, native_losses, guard_ids = [], [], []
    t_guard = time.monotonic()
    for source_id in args.guard_sources:
        anchor = source_image(source_id)
        fn, _ = generate(source_id, anchor, native_full(T), args.seed, f"{source_id}_guard_native")
        fc, _ = generate(source_id, anchor, candidate, args.seed, f"{source_id}_guard_candidate")
        mn = evaluate(anchor, fn)
        mc = evaluate(anchor, fc)
        cand_losses.append(mc["anchor_lpips"])
        native_losses.append(mn["anchor_lpips"])
        guard_ids.append(source_id)
        guard_record["rows"].append({
            "source": source_id, "native": mn, "candidate": mc,
            "delta_lpips": mc["anchor_lpips"] - mn["anchor_lpips"],
        })
        log("guard source", source_id, "delta LPIPS", guard_record["rows"][-1]["delta_lpips"])
        del fn, fc
    dec = guard_decision(
        np.asarray(cand_losses), np.asarray(native_losses),
        sources=np.asarray(guard_ids), delta_NI=0.0, level=0.95,
        B=args.bootstrap, bootstrap_seed=2027, candidate_gamma=candidate,
    )
    guard_record.update({
        "deploy": bool(dec.deploy), "upper_bound": float(dec.upper_bound),
        "delta_NI": float(dec.delta_NI), "n_sources": int(dec.n_sources),
        "reason": dec.reason, "seconds": time.monotonic() - t_guard,
    })
    log("guard", dec.deploy, f"upper={dec.upper_bound:.6f}", dec.reason)
else:
    dec = None

heldout_rows = []
if args.heldout_sources:
    t_eval = time.monotonic()
    for source_id in args.heldout_sources:
        anchor = source_image(source_id)
        fn, _ = generate(source_id, anchor, native_full(T), args.seed, f"{source_id}_heldout_native")
        mn = evaluate(anchor, fn)
        row = {"source": source_id, "native": mn}
        if candidate is not None:
            fc, _ = generate(source_id, anchor, candidate, args.seed, f"{source_id}_heldout_candidate_diagnostic")
            mc = evaluate(anchor, fc)
            row["candidate_diagnostic"] = mc
            row["delta_lpips_candidate_minus_native"] = mc["anchor_lpips"] - mn["anchor_lpips"]
            row["delta_dino_candidate_minus_native"] = mc["dino_cosine"] - mn["dino_cosine"]
            row["candidate_is_deployed"] = bool(guard_record["deploy"])
            del fc
        row["deployed_arm"] = candidate_name if guard_record["deploy"] else "Native-Full"
        heldout_rows.append(row)
        log("heldout", source_id, "deployed", row["deployed_arm"],
            "candidate delta", row.get("delta_lpips_candidate_minus_native"))
        del fn
    eval_seconds = time.monotonic() - t_eval
else:
    eval_seconds = 0.0

contract.close()
torch.cuda.synchronize()
model_configs = [
    MODEL / "model_index.json",
    MODEL / "transformer" / "config.json",
    MODEL / "vae" / "config.json",
    MODEL / "scheduler" / "scheduler_config.json",
]
manifest = {
    "scope": "CogVideoX-5B-I2V relocated interior latent-slot experiment; not stock first-frame I2V",
    "condition_site": {
        "frame_index": P,
        "temporal_factor": int(contract.factor),
        "latent_slot_zero_based": int(contract.slot),
        "latent_frames": int(contract.n),
        "native_reference": "gamma=1 on the relocated interior slot",
        "null_path": "gamma=0 zero condition channels on the relocated interior slot",
    },
    "model": str(MODEL),
    "model_config_sha256": {str(p.relative_to(MODEL)): sha256_file(p) for p in model_configs if p.is_file()},
    "model_weight_files": [{"path": str(p.relative_to(MODEL)), "bytes": p.stat().st_size}
                           for p in sorted(MODEL.rglob("*.safetensors"))],
    "code_sha256": {
        "runner": sha256_file(Path(__file__).resolve()),
        "interior_contract": sha256_file(Path(interior_contract.__file__)),
    },
    "input_sha256": {sid: sha256_file(REFS / f"{sid}.png") for sid in all_sources},
    "environment": {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "diffusers": __import__("diffusers").__version__,
        "transformers": __import__("transformers").__version__,
        "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0),
    },
    "protocol": {
        "prompt": args.prompt, "seed": args.seed, "floor_seed": FLOOR_SEED, "steps": T,
        "frames": NFR, "p": P, "height": args.height, "width": args.width,
        "guidance": args.guidance, "m": args.m, "eps": args.eps,
        "gamma_center": args.center, "probe_pair_same_anchor": True,
        "probe_pair_same_seed": True, "probe_and_guard_sources_disjoint": True,
        "delta_NI": 0.0, "guard_metric": "LPIPS-Alex at frame p",
        "heldout_n": len(args.heldout_sources),
    },
}
result = {
    "manifest": manifest,
    "probe": probe_record,
    "candidate": {"name": candidate_name, "gamma": None if candidate is None else candidate.tolist(),
                  "alpha_bar": None if alpha_bars is None else alpha_bars.tolist()},
    "guard": guard_record,
    "heldout": {"rows": heldout_rows, "seconds": eval_seconds},
    "timing": {
        "total_seconds": time.monotonic() - t_start,
        "generation_count": len(records),
        "mean_generation_seconds": float(np.mean([r["seconds"] for r in records])),
        "sd_generation_seconds": float(np.std([r["seconds"] for r in records], ddof=1)) if len(records) > 1 else 0.0,
        "peak_allocated_bytes": int(max(r["peak_allocated_bytes"] for r in records)),
        "peak_reserved_bytes": int(max(r["peak_reserved_bytes"] for r in records)),
    },
    "runs": records,
    "limitations": [
        f"{len(args.probe_sources)} probe sources, {len(args.guard_sources)} reserved guard sources, "
        f"and {len(args.heldout_sources)} held-out sources",
        "descriptive small-n study; no confirmatory significance claim",
        "DINOv2 features estimate the response operator; LPIPS-Alex is the guard metric",
        "null-path seed-variation floor is an operational noise estimate, not a calibrated population variance",
        "gamma=1 is the relocated interior reference, not the stock first-frame I2V endpoint",
    ],
}
save_json(OUT / "run_manifest.json", manifest)
save_json(OUT / "e2e_results.json", result)
save_json(OUT / "progress.json", {"stage": "complete", "runs": records, "result": result})
log("DONE", OUT / "e2e_results.json", "deploy", guard_record.get("deploy"), "candidate", candidate_name)
