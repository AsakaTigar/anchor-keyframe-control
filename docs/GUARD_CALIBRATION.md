# Three-source guard calibration stress

The one-sided BCa guard in `anchor/guard.py` compares an upper bound for the
mean candidate-minus-native loss with a zero non-inferiority margin. A
nominal 95% bound requires coverage; three calibration sources do not by
themselves establish it.

`python scripts/simulate_guard_small_sample.py` reproduces a synthetic
stress test with 5,000 independent draws of three source differences from
`N(0.01, 0.1²)`. The true mean is above the zero margin, so an upper bound at
or below zero is a false pass. With the released BCa calculation, 10,000
bootstrap resamples and fixed bootstrap seed 2027, 818/5,000 trials pass
(16.36%; Wilson 95% Monte Carlo interval 15.36–17.41%). The first 100
vectorized upper bounds agree exactly with the released scalar function.
The simulation seed and full output are in
[`guard_small_sample_simulation.json`](guard_small_sample_simulation.json).

There is also an analytic lower bound in this example: all three draws are
negative with probability `Phi(-0.1)^3 = 9.74%`. Every bootstrap resample of
such a draw is negative, so its upper bound passes the zero margin even
though the population mean is positive. `Phi` is the standard normal CDF.

The same synthetic model with 12 sources yielded 183/5,000 false passes
(3.66%; Wilson 95% Monte Carlo interval 3.17–4.22%). The first 100 vectorized
upper bounds match the scalar implementation within 2.1e-17. Reproduce this
part with the following command; the output path must not already exist:

```sh
python scripts/simulate_guard_coverage.py --code . --sources 12 --output guard_n12_reproduced.json
```

The frozen output is in
[`guard_twelve_source_simulation.json`](guard_twelve_source_simulation.json).
With the same normal standard deviation but mean 0.001, closer to the zero
margin, the 12-source check instead passed 337/5,000 trials (6.74%; Wilson
95% Monte Carlo interval 6.08–7.47%). The true mean is still above the margin.
The first 100 bounds matched the scalar code within 2.8e-17. To reproduce it,
add `--mean 0.001` and use a new output filename. Its result is recorded in
[`guard_twelve_source_near_boundary.json`](guard_twelve_source_near_boundary.json).
Both 12-source checks use synthetic normal data; they do not establish the
guard's coverage for video data or other distributions.

This is a synthetic calibration check, not an estimate of the failure rate
on video data. It shows that a three-source guard outcome should be treated as
a descriptive numerical decision, not a validated population certificate.
Larger independent calibration and an explicit coverage assessment are needed.
The experiment runners and guard algorithm are unchanged.
