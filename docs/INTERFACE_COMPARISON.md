# Matched interface examples

This is a small descriptive comparison, not a controlled estimate of the
effect of interface alone. The backbone changes with the interface. For each
backbone the two arms use the same input, prompt, seed, guidance and interior
conditioning site. Native-Full uses the condition for all 12 denoising steps;
skip-4 omits it for the first four steps. The adapters are specific to each
backbone: relocated image-condition channels (CogVideoX), VACE residual scale
(Wan), and the interior condition-token prefix (LTX). The generated-frame
latent trajectory remains active throughout. The runner checks the adapter
call counts and the condition-token layout.

The fixed input specification is `interface_davis_design.json`. Its two source
frames were selected from the frozen independent DAVIS validation split before
generating the examples. Use the official DAVIS 2017 TrainVal 480p archive
under its terms and prepare the images with:

```bash
python scripts/freeze_anchor_independent_davis.py /data/DAVIS-2017-trainval-480p.zip /data/independent-refs
```

The runner checks the PNG **byte** hashes in the design. Different Pillow or
PNG encoder versions can produce different bytes for identical decoded pixels;
the command will refuse such inputs even if their pixel content is identical.

Prepare locally cached snapshots of CogVideoX-5b-I2V, Wan2.1-VACE-1.3B-diffusers,
and LTX-Video-0.9.5. The latter two runs used revisions
`ec4d2cb062b548996b179d493fdd05340de702a1` and
`e58e28c39631af4d1468ee57a853764e11c1d37e`, respectively. The matched
CogVideoX run recorded its local model path, but did not record a complete
checkpoint digest. `interior_run_provenance.json` describes a separate
CogVideoX experiment; exact identity between those snapshots is unverified.
The runs used Diffusers 0.35.2 and a cached LPIPS-Alex v0.1
backbone. Checkpoint licensing, CUDA, Torch, Transformers, Accelerate, LPIPS and
their compatible dependencies must be satisfied locally. The original runs used
different GPU and Torch environments; exact image or score reproduction across
environments is not guaranteed.

Run from the repository root; each output directory must be new:

```bash
python scripts/run_interface_examples.py --interface concat --model /models/CogVideoX-5b-I2V --design docs/interface_davis_design.json --inputs /data/independent-refs --output /runs/concat-pairs
python scripts/run_interface_examples.py --interface mask --model /models/Wan2.1-VACE-1.3B-diffusers --design docs/interface_davis_design.json --inputs /data/independent-refs --output /runs/mask-pairs
python scripts/run_interface_examples.py --interface token --model /models/LTX-Video-0.9.5 --design docs/interface_davis_design.json --inputs /data/independent-refs --output /runs/token-pairs
```

The command saves selected generated frames, a local copy of each reference,
per-frame hashes, timing, environment information, and frame-24 LPIPS in its
output directory. The result records and the source images remain subject to
the terms of their respective datasets and models. This repository does not
include the frames, model weights, or restricted SSv2 data. The numeric
records, schedules and frame hashes from the matched DAVIS runs are in
`interface_davis_results.json`; local filesystem paths have been removed.

The recorded skip-minus-Native-Full LPIPS values for `bmx-trees` and `goat`
were, respectively, -0.1213 and -0.2620 for concat, +0.2332 and +0.2799 for
mask, and +0.138 and +0.193 for token. These are two source-level examples,
not a population estimate. The released runner is adapted from the executed
script with SHA-256 `d55c67cd870a092f21d2ad8654d5bc08187d549976a8262f2a8c407b3c6a4fb8`;
the adaptation only adds the repository import path and generalizes an input
hash error message.
