"""Stress-test the frozen three-source BCa guard on synthetic IID differences."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from anchor.bootstrap import bca_upper_bound

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, help='optional path for the JSON result')
args = parser.parse_args()


def sampled_bca_batch(samples, indices):
    boot = samples[:, indices].mean(axis=2)
    point = samples.mean(axis=1)
    z0 = norm.ppf(np.clip((boot < point[:, None]).mean(axis=1), 1e-6, 1 - 1e-6))
    loo = (samples.sum(axis=1, keepdims=True) - samples) / 2.0
    d = loo.mean(axis=1, keepdims=True) - loo
    denominator = 6 * np.power(np.sum(d * d, axis=1), 1.5)
    acceleration = np.divide(np.sum(d ** 3, axis=1), denominator,
                             out=np.zeros(len(samples)), where=denominator != 0)
    zq = norm.ppf(0.95)
    term = z0 + zq
    denom = 1 - acceleration * term
    adjusted = np.where(np.abs(denom) < 1e-12, 0.95,
                        norm.cdf(z0 + term / denom))
    position = np.clip(adjusted, 1e-4, 1 - 1e-4) * (boot.shape[1] - 1)
    lower = np.floor(position).astype(int)
    upper = np.ceil(position).astype(int)
    ordered = np.sort(boot, axis=1)
    row = np.arange(len(samples))
    return ordered[row, lower] + (ordered[row, upper] - ordered[row, lower]) * (position - lower)


trials, resamples, seed = 5000, 10000, 20261208
samples = np.random.default_rng(seed).normal(0.01, 0.1, size=(trials, 3))
indices = np.random.default_rng(2027).integers(0, 3, size=(resamples, 3))
upper = np.concatenate([sampled_bca_batch(samples[i:i + 100], indices)
                        for i in range(0, trials, 100)])
direct = np.array([bca_upper_bound(row, level=0.95, B=resamples, seed=2027)
                   for row in samples[:100]])
np.testing.assert_allclose(upper[:100], direct, rtol=0, atol=1e-14)
false_passes = int(np.sum(upper <= 0))
rate = false_passes / trials
all_negative = np.all(samples < 0, axis=1)
assert np.all(upper[all_negative] < 0)
analytic_lower_bound = float(norm.cdf(-0.01 / 0.1) ** 3)
z = norm.ppf(0.975)
center = (rate + z * z / (2 * trials)) / (1 + z * z / trials)
radius = z * np.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
report = {'setting': 'IID N(0.01,0.1^2) candidate-minus-native source differences',
          'true_mean': 0.01, 'noninferiority_margin': 0.0, 'sources': 3,
          'trials': trials, 'simulation_seed': seed, 'bootstrap_seed': 2027,
          'bootstrap_resamples': resamples, 'false_passes': false_passes,
          'false_pass_rate': rate, 'wilson_95_interval': [float(center - radius), float(center + radius)],
          'all_negative_trials': int(all_negative.sum()),
          'analytic_false_pass_lower_bound': analytic_lower_bound,
          'first_100_match_public_implementation_max_abs': float(np.max(np.abs(upper[:100] - direct))),
          'scope': 'Synthetic calibration stress only; not an estimate for the real video-domain distribution.'}
if args.output:
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2))
