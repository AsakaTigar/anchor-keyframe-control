# Re-run the corrected ANCHOR interior experiment

The audited 32-generation run used a Tesla V100-SXM2-32GB, PyTorch `2.4.1+cu121`,
Diffusers `0.35.2` and Transformers `4.46.3`. The archived code paths and GPU
versions are recorded in `interior_run_provenance.json`. The portable runner uses
the same probe, adapter, guard and evaluation logic with explicit model and input
paths. The archived exact runner and its results are available in the companion
revision bundle. The portable command creates its own new run manifest.

1. Install the CPU and GPU dependencies. Use a CUDA-enabled PyTorch build and
   pin the archived Diffusers and Transformers versions when reproducing that run.
   Install Accelerate for the Diffusers CPU-offload path.

   ```bash
   python -m pip install -r requirements.txt -r requirements-gpu.txt
   python -m pip install 'diffusers==0.35.2' 'transformers==4.46.3' accelerate
   ```

2. Obtain local snapshots of [CogVideoX-5B-I2V](https://huggingface.co/zai-org/CogVideoX-5b-I2V)
   and [DINOv2-base](https://huggingface.co/facebook/dinov2-base). Check the
   CogVideoX configuration hashes and shard filenames and sizes against
   `interior_run_provenance.json`.
   Download and cache torchvision's AlexNet weights in the same environment so
   LPIPS-Alex can initialize on the GPU node without network access.

   ```bash
   python -c 'from torchvision.models import alexnet, AlexNet_Weights; alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)'
   ```

3. Download the official [DAVIS 2017 TrainVal 480p archive](https://davischallenge.org/davis2017/code.html).
   Prepare the eight inputs from its first frames. The tool validates both the
   archive JPEG bytes and decoded RGB pixels. PNG encoder differences can change
   the PNG container hash while preserving the exact input pixels.

   ```bash
   python scripts/prepare_davis_refs.py /data/DAVIS-2017-trainval-480p.zip /data/anchor-refs
   ```

4. Run the archived protocol. The output directory must be new.

   ```bash
   python scripts/run_interior_e2e.py \
     --model /models/CogVideoX-5b-I2V --dino-dir /models/dinov2-base \
     --refs /data/anchor-refs --out /runs/anchor-interior-seed42 \
     --steps 30 --height 480 --width 720 --frames 49 --p 24 \
     --seed 42 --floor-seed 42 --m 4 --eps 0.1 --center 0.5 \
     --guidance 6 --bootstrap 10000 --prompt 'a high quality video of the scene' \
     --probe-sources tier_c_01 tier_c_02 tier_c_03 \
     --guard-sources tier_c_04 tier_c_05 tier_c_06 \
     --heldout-sources tier_c_07 tier_c_08
   ```

At frame 24, the four-frame temporal compression maps to latent slot 6. The
runner compares candidates to all-on conditioning at the relocated slot and uses
LPIPS-Alex with the zero non-inferiority margin for the independent guard. A
candidate requires a deployable regime from the probe. The archived experiment
abstained, so its held-out metrics describe the all-on baseline. Neither a guard
certificate nor a non-native held-out gain is claimed for that run. The legacy
DAVIS/SSv2 table scripts operate on input CSVs and do not reconstruct unavailable
historical trial records.

The eight-step pilot uses the same eight inputs, split, prompt, frame count,
interior slot, and guard margin. Use the same command with a new output path,
`--steps 8 --seed 123 --floor-seed 123`, and Transformers `4.57.1` to match
its recorded environment. The probe proposed `K=1`, the guard vetoed it,
and the runner recorded both schedules on the two held-out inputs as a
diagnostic. Those candidate generations did not constitute deployment.

The independent 12-scene replication uses the same eight-step configuration.
The companion evidence bundle contains `freeze_anchor_independent_davis.py`
and `anchor-independent-design.json`. Run the freeze script on the same DAVIS
archive to recover the predeclared split and check the source JPEG hashes.
Pass the three scene lists to the eight-step command with `--probe-sources`,
`--guard-sources`, and `--heldout-sources`. The independent run abstained at
the probe stage and evaluated four held-out sources under Native-Full.

The local split and adapter contract can be verified without a GPU:

```bash
python -m pytest -q
python scripts/run_interior_e2e.py --help
```
