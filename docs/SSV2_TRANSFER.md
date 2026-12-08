# Matched SSv2 transfer examples

The journal revision compares two preselected SSv2 references with the two
DAVIS examples from [the interface protocol](INTERFACE_COMPARISON.md). On
CogVideoX, each source uses the same reference, prompt, seed, interior slot,
49-frame geometry, 12 denoising steps and guidance 6.0 in both arms; the
skip-4 arm omits the first four conditioning steps. The two SSv2 sources are a
descriptive illustration, not a reconstruction of the historical 27-source
panel whose per-run records are unavailable.

Obtain SSv2 and the derived video shard under their applicable terms. The
source used here was `shard_0000.tar` from
[`zengxianyu/sthv2-frame-pairs`](https://huggingface.co/datasets/zengxianyu/sthv2-frame-pairs)
at repository revision `2782b98e40258049d4bb7fe3a58d06b0509eb7e4`. The
shard and videos are not included in this repository. The frozen salt, source
IDs, video hashes, input PNG hashes and shard SHA-256 are in
[`ssv2_source_design.json`](ssv2_source_design.json). The two sources were
selected by hash order before the generations. Decode their first frames:

```bash
python scripts/prepare_ssv2_transfer_examples.py /data/shard_0000.tar /data/ssv2-transfer-refs
```

The checked reconstruction used FFmpeg 8.1.1. The script verifies PNG **byte**
hashes; another decoder or encoder version may produce different bytes even
for the same decoded image, and will stop at the hash check. The generation
runner then resizes each reference to 720×480 using Pillow LANCZOS. Set up a
local CogVideoX-5b-I2V snapshot and compatible GPU dependencies as described
in the interface protocol, then run:

```bash
python scripts/run_interface_examples.py --interface concat --model /models/CogVideoX-5b-I2V --design docs/interface_ssv2_design.json --inputs /data/ssv2-transfer-refs --output /runs/ssv2-pairs
python scripts/verify_ssv2_lpips.py /runs/ssv2-pairs /runs/ssv2-lpips-recheck.json
```

The second command uses the upstream `lpips` package, checks the saved input
and generated PNG hashes against that run's own `results.json`, and rescales
the images through a separate torchvision/PIL preprocessing path. It records
the package versions and a digest of the loaded LPIPS model state. It does
not independently validate the learned LPIPS weights. Generation across
different hardware or software versions may not be bit-identical.

[`interface_ssv2_results.json`](interface_ssv2_results.json) contains only the
recorded numeric scores, schedules, hashes and environment metadata. The
recorded Native-Full/skip-4 LPIPS values are 0.162/0.309 for `48037` and
0.274/0.183 for `167388`. The separate CPU recheck differed from those
generation records by less than 6×10⁻⁸. The original run used Diffusers
0.35.2, PyTorch 2.10.0+cu128, and an NVIDIA PG506-232; the complete CogVideoX
checkpoint digest was not preserved, so exact checkpoint identity cannot be
independently confirmed. Some generated outputs contain watermark-like text,
which was retained in the paper's figure. No videos, reference images, generated
frames, weights or manuscript files are redistributed here.
