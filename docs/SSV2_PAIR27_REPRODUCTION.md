# Exploratory 27-source SSv2 paired panel

This is a newly run fixed-schedule comparison, designed after earlier studies.
It does not reconstruct the missing historical four-arm SSv2 experiment. The
frozen design selects 27 additional videos from one derived shard, with seeds
42 and 123, 12 denoising steps and target frame 24. For each pair, the native
arm uses the relocated all-on condition and the skip arm omits conditioning
for the first four steps. Scores are anchor-frame LPIPS-Alex v0.1; they are
not video-quality or deployment metrics. Some generated frames contained
visible watermarks. The sampling frame is a single shard, not all SSv2.

The current checkout contains no dataset videos, decoded frames, generated images,
model weights, or manuscript. Acquire the source shard and weights separately
under their applicable terms. The design records the shard revision and file
hashes. A comparison of the selected video bytes to a separately hosted copy
is included as metadata; this agreement does not prove official provenance.

From the repository root, prepare the references (FFmpeg must be on PATH):

```sh
python scripts/prepare_ssv2_pair27_refs.py --archive /path/to/shard-0000.tar \
  --design docs/ssv2_pair27_design.json --output /private/path/refs
```

The command checks the entire shard, each selected video, and each extracted
PNG against the frozen hashes. If PNG bytes differ, use the recorded decoding
environment rather than silently accepting a different input. The authors'
run used CogVideoX-5B-I2V on a Tesla V100-SXM2-32GB with PyTorch 2.4.1+cu121,
Diffusers 0.35.2 and Transformers 4.57.1. Supply the same model revision and
check the generated `manifest.json` for exact weight/config hashes. With the
GPU dependencies installed, run:

```sh
python scripts/run_ssv2_pair27.py --model /private/path/CogVideoX-5b-I2V \
  --code . --refs /private/path/refs --design docs/ssv2_pair27_design.json \
  --expected-design-sha256 2be9c84882eb01cce20b7e2408bc8a5787b979c9f847ddf4c62aa2d91755d0aa \
  --output /private/path/pair27-run
python scripts/audit_ssv2_pair27.py --run /private/path/pair27-run \
  --refs /private/path/refs --design docs/ssv2_pair27_design.json \
  --comparison docs/ssv2_pair27_archive_comparison.json --code . \
  --output /private/path/pair27-audit.json
python scripts/recheck_ssv2_pair27_lpips.py --run /private/path/pair27-run \
  --audit /private/path/pair27-audit.json --output /private/path/pair27-lpips.json
```

The runner saves atomic per-arm rows and validates completed rows before
resuming. The audit verifies source selection, reference and frame hashes,
then averages paired skip-minus-native differences over seeds per source and
reports a source-level BCa interval (10,000 resamples, seed 2027). The separate
CPU recheck calls upstream LPIPS using the same model family. Neither check
regenerates model outputs. The comparison metadata is an authors' recorded
byte comparison; independently establishing it requires access to both copies.
