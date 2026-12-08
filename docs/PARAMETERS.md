# ANCHOR hyperparameters

Two categories are distinguished: **paper-fixed** values reported in the
manuscript, and **released defaults** chosen for this reference
implementation where the manuscript defers to the supplement or does
not specify a number. Released defaults are parameters of *this*
implementation, not claims about the authors' original runs.

## Generation protocol

| item | value | source |
|---|---|---|
| backbone (main) | CogVideoX-5B-I2V | paper §V |
| resolution / frames | 480 × 720 × 49 | paper §V |
| sampler | DDIM | paper §V |
| reverse steps T | 30 | paper §V |
| guidance scale | 6.0 | released default |
| requested anchor frame p | 24 | paper §V |
| seeds | corrected experiments use a specified single seed per run; the historical table reports two seeds per source | experiment manifests; historical raw manifests unavailable |

## Probe (Stage 1)

| item | value | source |
|---|---|---|
| design | Rademacher v ∈ {−1,+1}^T, symmetric ±ε | paper Eq. (4) |
| ε | 0.1 | released default (probe radius in schedule space) |
| ridge μ on second difference | 1e-2 | released default |
| probe pairs m | 24 in the illustrative budget sweep; 4 in the corrected reported V100 runs | paper §IV-A; run manifests |
| early window K0 | ⌈T/6⌉; 5 when T=30 | paper §IV-A |
| forward passes per probe | 2 (paired; no back-prop) | paper Eq. (4) |
| probe budget total | 2m = 48 generations for m=24; 8 for m=4, plus null/calibration/evaluation runs | derived |

## Classification (Stage 2)

| item | value | source |
|---|---|---|
| noise floor | h = 3·σ̂²_probe | paper §IV-B |
| confidence level | 95 % two-sided for R and S | paper Eq. (6) |
| bootstrap | BCa over sources; B = 10⁴; seed 2027 | paper §IV-B |
| minimum sources | 3 | released default |

## Guard (Stage 3)

| item | value | source |
|---|---|---|
| margin δ_NI | 0 | paper Eq. (8) |
| bound | one-sided source-bootstrap upper bound, nominal level 1−η | paper Eq. (8); small-sample coverage unvalidated |
| η | 0.05 | paper Table III |
| seeds per source | averaged before inference | paper §V |
| missing / failed check | γ = 1 (Native-Full at the declared condition site) | paper Eq. (8) |

## Candidates (paper §IV-C)

| regime | schedule | notes |
|---|---|---|
| Wall / Uncertain | γ ≡ 1 | Native-Full |
| Persistent | 1[s > 1] (micro-skip K = 1) | paper §IV-C |
| Droppable | σ(α(logSNR_s − τ)) | (α, τ) frozen before target evaluation |
| historical locked-lane candidate | manually nominated; exact selection provenance is unavailable | paper Table III |
| τ | −4.495 | paper §V (frozen from T = 30 calibration) |
| α | 4.0 | released default |

## Statistics in the tables

| item | value | source |
|---|---|---|
| SSv2 panel | 27 sources × 2 seeds × 4 arms | paper Table II |
| DAVIS lane | 10 train + 10 val sources × 2 seeds | paper Table III |
| interval | BCa 95 %, source-level | paper Tables II–III |
| W/T/L | per source, candidate vs Native-Full | paper Tables II–III |
| multiplicity | Holm across the three SSv2 fixed arms | paper Table II |
| sign-flip permutation | B = 2·10⁴ | released default |

The historical SSv2 and DAVIS aggregates lack their measured per-run
manifests. The source-level BCa guard is a numerical decision rule; a
synthetic three-source stress test found undercoverage, so its nominal
confidence level is not a validated population guarantee.
