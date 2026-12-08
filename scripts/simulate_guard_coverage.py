"""Check source-level BCa guard coverage under one synthetic normal model."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--sources', type=int, required=True)
    parser.add_argument('--mean', type=float, default=0.01,
                        help='true mean of candidate-minus-native differences')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert args.sources >= 3 and not args.output.exists()
    if not math.isfinite(args.mean) or args.mean <= 0:
        parser.error('--mean must be finite and positive for false-pass counting')
    sys.path.insert(0, str(args.code.resolve()))
    from anchor.bootstrap import bca_upper_bound

    n, trials, resamples = args.sources, 5000, 10000
    samples = np.random.default_rng(20261208).normal(args.mean, 0.1, size=(trials, n))
    indices = np.random.default_rng(2027).integers(0, n, size=(resamples, n))
    bounds = []
    for start in range(0, trials, 20):
        batch = samples[start:start + 20]
        boot = batch[:, indices].mean(axis=2)
        point = batch.mean(axis=1)
        z0 = norm.ppf(np.clip((boot < point[:, None]).mean(axis=1), 1e-6, 1-1e-6))
        loo = (batch.sum(axis=1, keepdims=True)-batch)/(n-1)
        d = loo.mean(axis=1, keepdims=True)-loo
        denominator = 6*np.power(np.sum(d*d, axis=1), 1.5)
        acceleration = np.divide(np.sum(d**3, axis=1), denominator,
                                 out=np.zeros(len(batch)), where=denominator != 0)
        term = z0+norm.ppf(0.95)
        denom = 1-acceleration*term
        adjusted = np.where(np.abs(denom) < 1e-12, 0.95, norm.cdf(z0+term/denom))
        position = np.clip(adjusted, 1e-4, 1-1e-4)*(resamples-1)
        lower, upper = np.floor(position).astype(int), np.ceil(position).astype(int)
        ordered = np.sort(boot, axis=1)
        rows = np.arange(len(batch))
        bounds.extend(ordered[rows, lower]+(ordered[rows, upper]-ordered[rows, lower])*(position-lower))
    bounds = np.asarray(bounds)
    direct = np.array([bca_upper_bound(row, level=0.95, B=resamples, seed=2027) for row in samples[:100]])
    np.testing.assert_allclose(bounds[:100], direct, rtol=0, atol=1e-14)
    failures = int(np.sum(bounds <= 0))
    rate = failures/trials
    z = norm.ppf(0.975)
    center = (rate+z*z/(2*trials))/(1+z*z/trials)
    radius = z*np.sqrt(rate*(1-rate)/trials+z*z/(4*trials*trials))/(1+z*z/trials)
    result = {'setting': f'IID N({args.mean:g},0.1^2) candidate-minus-native differences',
              'sources': n, 'trials': trials, 'bootstrap_resamples': resamples,
              'simulation_seed': 20261208, 'bootstrap_seed': 2027, 'false_passes': failures,
              'false_pass_rate': rate, 'wilson_95_interval': [float(center-radius), float(center+radius)],
              'first_100_match_public_implementation_max_abs': float(np.max(np.abs(bounds[:100]-direct))),
              'scope': 'Synthetic calibration stress for one distribution, not an error estimate on video data.'}
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
