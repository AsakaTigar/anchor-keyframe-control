# ANCHOR — reference implementation

Prepared with the IEEE Transactions on Consumer Electronics revision of

> **ANCHOR: Probe, Classify, Gate — Interface- and Domain-Adaptive
> Keyframe Control for Video Diffusion**

Public repository: <https://github.com/AsakaTigar/anchor-keyframe-control>.
This revision artifact adds the corrected interior experiment to the public
baseline checkout. Consult the repository history for the version available online.

This repository contains the controller and its statistics, written to
be re-implementable from the paper alone:

| component | module | paper reference |
|---|---|---|
| signed paired probe (Rademacher, ridge + 2nd-difference) | `anchor/probe.py` | Stage 1, Eq. (4) |
| source-level BCa bootstrap | `anchor/bootstrap.py` | §IV, Stage 2/3 |
| four-way classifier (Wall / Persistent / Droppable / Uncertain) | `anchor/classify.py` | Eq. (6) |
| target-domain non-inferiority guard | `anchor/guard.py` | Eq. (8) |
| candidate schedules (native, skip-K, log-SNR sigmoid) | `anchor/candidates.py` | §IV-C |
| metrics (anchor LPIPS, temporal consistency, leakage) | `anchor/metrics.py` | §V |
| backbone adapters (no weights shipped) | `anchor/backbones/` | §III-A |

**No third-party video-diffusion weights are redistributed.** Backbones
are accessed through the adapter protocol
(`anchor/backbones/base.py`); a CogVideoX-5B-I2V wrapper is provided
and expects a local model copy (`COGVIDEOX_I2V_DIR`).

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # numpy scipy (CPU: probe/statistics)
# optional, for LPIPS + backbone wrappers:
pip install -r requirements-gpu.txt      # torch diffusers lpips opencv-python
```

## Quickstart (CPU)

```bash
# 1) probe -> classify on the synthetic adapter
python scripts/run_probe.py --backbone synthetic --sources 6 --m 16 --T 12

# 2) guard on a calibration CSV
python scripts/run_guard.py --csv examples/davis_lane_example.csv \
    --candidate candidate --native native --delta-NI 0

# 3) aggregate the DAVIS panel from a per-run CSV
python scripts/reproduce_table3.py --csv examples/davis_lane_example.csv

# 4) aggregate the SSv2 panel from a per-run CSV
python scripts/reproduce_table2.py --csv examples/ssv2_example.csv

# 5) unit tests
python -m pytest -q tests/
```

The SSv2 panel is Table II in the revision. The DAVIS panel cited as Table IV
in the review is Table III in the revision.
`examples/*.csv` are **synthetic values with the published shape**
(10+10 DAVIS sources, 27 SSv2 sources × 2 seeds × 4 arms) so that every
script runs end-to-end without restricted data. They are clearly not
the measured numbers. The historical per-run manifests for these tables are
unavailable in this artifact. The scripts can still be exercised on the example
CSVs, and the archived interior-keyframe run has separate evidence.

## Real backbones

```bash
export COGVIDEOX_I2V_DIR=/path/to/CogVideoX-5b-I2V
python scripts/run_probe.py --backbone cogvideox --sources 5 --m 24 \
    --anchors /path/to/davis_first_frames --p 24 --T 30
```

The CogVideoX wrapper scales the native condition channels per denoising
step: CogVideoX I2V concatenates the encoded anchor latents to the noisy
latents along the channel axis, and the wrapper multiplies that
condition half by `gamma_s` for the current step. In this legacy wrapper,
`gamma == 1` leaves those channels unscaled; `gamma == 0` removes them.
This documents the first-frame interpolant in Eq. (1), not a claim of
bit-exact parity for every model configuration. The corrected interior
experiment uses the separate runner below.

## Interior-keyframe experiment

For the separate new 27-source paired SSv2 panel and its hash-checked inputs,
see [SSv2 paired-panel reproduction](docs/SSV2_PAIR27_REPRODUCTION.md).

The corrected entry point is `scripts/run_interior_e2e.py`. It moves the
image condition into the interior latent slot before applying schedules.
The reference baseline is all-on conditioning at that same interior slot.
The earlier `run_probe.py --backbone cogvideox` example scales the native
first-frame path and is retained as a legacy software demonstration.

See [the interior-run protocol](docs/INTERIOR_REPRODUCTION.md) for model setup,
the eight verified DAVIS inputs, the probe/guard/held-out split, and the portable
entry point. The archived 32-generation experiment returned `Uncertain` and
abstained to the all-on interior baseline without proposing a candidate. In the
archived eight-step run, the probe classified `Persistent` and proposed `K=1`.
The source-level guard vetoed deployment because the one-sided upper bound on
candidate-minus-native LPIPS was +0.03925, above the prespecified zero margin.
With only three calibration sources, the bound's nominal coverage is not
established; see the [small-sample guard stress test](docs/GUARD_CALIBRATION.md).
The repository also contains frozen DAVIS split recipes and numerical records
for a 12-scene independent replication and a 12-step animal-scene trial. Their
classifier and guard outcomes can be checked with
`python scripts/audit_public_records.py`; these checks use logged source-level
summaries rather than regenerating the videos.

The matched qualitative comparison across the concat, mask and token
interfaces has a separate generation entry point. See
[the interface comparison protocol](docs/INTERFACE_COMPARISON.md) for the
frozen DAVIS inputs, checkpoint revisions, generation settings and limitations.
The [SSv2 transfer protocol](docs/SSV2_TRANSFER.md) documents the two
preselected source frames, matched schedules and independent CPU recheck.

## Repo layout

```
anchor/                 controller + statistics (importable package)
  backbones/            adapter protocol, synthetic + CogVideoX wrappers
scripts/                run_probe, run_guard, reproduce_table2/3
examples/              synthetic CSVs with the published schema
tests/                 pytest suite (probe recovery, classifier, guard, BCa)
docs/PARAMETERS.md     every hyperparameter, paper-fixed vs released default
docs/PROTOCOL.md       generation protocol and arm definitions
```

## What is verified here

- `tests/test_core.py` checks that the ridge probe recovers a known
  smooth operator, that the classifier implements all four quadrants,
  that the guard deploys/abstains correctly, and that BCa intervals
  behave on synthetic samples.
- The table scripts are exercised on the synthetic example CSVs.

## License

Code: MIT. The paper text and figures are not covered by this license.
Third-party datasets (DAVIS, SSv2) keep their own licenses; no video
frames are redistributed here.
