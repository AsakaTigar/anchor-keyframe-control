"""Generate paired Native-Full and skip-K interior examples on one interface."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@contextmanager
def mask_schedule(pipe, schedule):
    used = []

    def transformer_inputs(module, args, kwargs):
        scale = schedule[len(used) // 2]
        if scale == 0:
            kwargs['control_hidden_states_scale'] = torch.zeros_like(kwargs['control_hidden_states_scale'])
        used.append(scale)
        return args, kwargs

    hook = pipe.transformer.register_forward_pre_hook(transformer_inputs, with_kwargs=True)
    try:
        yield
        if used != np.repeat(schedule, 2).tolist():
            raise RuntimeError('VACE conditional and unconditional forwards did not both use the prescribed schedule')
    finally:
        hook.remove()


@contextmanager
def token_schedule(pipe, schedule):
    used = []
    prefix_length = 0
    prepare_latents = pipe.prepare_latents

    def prepare(*args, **kwargs):
        nonlocal prefix_length
        latents, condition_mask, video_coords, prefix_length = prepare_latents(*args, **kwargs)
        if prefix_length < 1 or not torch.all(condition_mask[:, :prefix_length] == 1):
            raise RuntimeError('The LTX interior keyframe did not produce a hard conditioning-token prefix')
        if not torch.all(condition_mask[:, prefix_length:] == 0):
            raise RuntimeError('The LTX interior condition also changed the generated-frame latent mask')
        return latents, condition_mask, video_coords, prefix_length

    def transformer_inputs(module, args, kwargs):
        keep = schedule[len(used)]
        used.append(keep)
        if keep:
            return args, kwargs
        patch_count = kwargs['hidden_states'].shape[1]
        if not all(kwargs[key].shape[-1] == patch_count for key in ('timestep', 'video_coords')):
            raise RuntimeError('LTX token coordinates or timesteps do not match the token count')
        kwargs['hidden_states'] = kwargs['hidden_states'][:, prefix_length:]
        kwargs['timestep'] = kwargs['timestep'][..., prefix_length:]
        kwargs['video_coords'] = kwargs['video_coords'][..., prefix_length:]
        return args, kwargs

    def transformer_outputs(module, args, kwargs, output):
        if used[-1]:
            return output
        noise = output[0]
        padding = noise.new_zeros((noise.shape[0], prefix_length, noise.shape[2]))
        return (torch.cat([padding, noise], dim=1), *output[1:])

    pipe.prepare_latents = prepare
    pre = pipe.transformer.register_forward_pre_hook(transformer_inputs, with_kwargs=True)
    post = pipe.transformer.register_forward_hook(transformer_outputs, with_kwargs=True)
    try:
        yield
        if used != list(schedule):
            raise RuntimeError('LTX forwards did not use the prescribed token schedule')
    finally:
        pre.remove()
        post.remove()
        pipe.prepare_latents = prepare_latents


def load_pipeline(interface, model, steps, frame, count):
    from diffusers import AutoencoderKLWan, CogVideoXImageToVideoPipeline, LTXConditionPipeline, WanVACEPipeline

    common = {'local_files_only': True, 'use_safetensors': True, 'torch_dtype': torch.float16}
    if interface == 'concat':
        from anchor.interior_contract import InteriorContract

        pipe = CogVideoXImageToVideoPipeline.from_pretrained(model, **common)
        contract = InteriorContract(pipe=pipe, p=frame, frames=count, steps=steps)
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
    elif interface == 'mask':
        vae = AutoencoderKLWan.from_pretrained(model, subfolder='vae', **{**common, 'torch_dtype': torch.float32})
        pipe = WanVACEPipeline.from_pretrained(model, vae=vae, **common)
        contract = None
    else:
        pipe = LTXConditionPipeline.from_pretrained(model, **common)
        pipe.vae.enable_tiling()
        contract = None
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe, contract


def generate(pipe, contract, interface, reference, frame, count, schedule, seed):
    width, height = reference.size
    args = {'prompt': 'a high quality video of the scene', 'height': height, 'width': width,
            'num_frames': count, 'num_inference_steps': len(schedule),
            'output_type': 'pil',
            'generator': torch.Generator(device='cpu').manual_seed(seed)}
    if interface == 'concat':
        contract.begin(schedule)
        video = pipe(image=reference, guidance_scale=6.0, **args)
        contract.verify()
    elif interface == 'mask':
        images = [Image.new('RGB', (width, height)) for _ in range(count)]
        masks = [Image.new('L', (width, height), 255) for _ in range(count)]
        images[frame] = reference
        masks[frame] = Image.new('L', (width, height), 0)
        with mask_schedule(pipe, schedule):
            video = pipe(video=images, mask=masks, guidance_scale=5.0, **args)
    else:
        with token_schedule(pipe, schedule):
            video = pipe(image=reference, frame_index=frame, strength=1.0, guidance_scale=5.0,
                         image_cond_noise_scale=0.0, decode_timestep=0.05, decode_noise_scale=0.025, **args)
    return video.frames[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--design', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--interface', choices=['concat', 'mask', 'token'], required=True)
    args = parser.parse_args()
    import diffusers
    from anchor.metrics import LPIPSMetric

    torch.set_num_threads(4)
    config = json.loads(args.design.read_text(encoding='utf-8'))
    steps, k, frame, count, seed = (config[key] for key in ('steps', 'skip', 'frame', 'frames', 'seed'))
    if not 0 < k < steps or not 0 < frame < count - 1:
        parser.error('Use a strictly interior conditioning frame and a nontrivial skip schedule')
    width, height = config['dimensions'][args.interface]
    references = {}
    for source, expected in config['sources'].items():
        path = args.inputs / f'{source}.png'
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Input failed hash validation: {path}')
        with Image.open(path) as image:
            references[source] = image.convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
    args.output.mkdir(parents=True, exist_ok=False)
    pipe, contract = load_pipeline(args.interface, str(args.model), steps, frame, count)
    metric = LPIPSMetric(net='alex', device='cpu')
    rows = []
    for source, image in references.items():
        for name, skip in [('native', 0), ('skip', k)]:
            schedule = np.ones(steps, dtype=np.float32)
            schedule[:skip] = 0
            print(f'Start {args.interface}/{source}/{name}', flush=True)
            start = time.monotonic()
            frames = generate(pipe, contract, args.interface, image, frame, count, schedule, seed)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            pixels = np.stack([np.asarray(item.convert('RGB')) for item in frames])
            if pixels.shape != (count, height, width, 3):
                raise RuntimeError(f'Unexpected generated video dimensions: {pixels.shape}')
            target = args.output / source / name
            target.mkdir(parents=True)
            hashes = {}
            for index in sorted({0, 8, 16, frame, 32, 40, count - 1}):
                output = target / f'{index:02d}.png'
                frames[index].save(output)
                hashes[str(index)] = sha256(output.read_bytes()).hexdigest()
            reference_path = target / 'reference.png'
            image.save(reference_path)
            row = {'source': source, 'arm': name, 'seconds': elapsed, 'gamma': schedule.tolist(),
                   'frame_hashes': hashes, 'video_pixel_sha256': sha256(pixels.tobytes()).hexdigest(),
                   'reference_sha256': sha256(reference_path.read_bytes()).hexdigest(),
                   'lpips': float(metric(image, frames[frame]))}
            rows.append(row)
            progress = {'interface': args.interface, 'design': config, 'rows': rows, 'model': str(args.model),
                        'diffusers': diffusers.__version__, 'torch': torch.__version__,
                        'gpu': torch.cuda.get_device_name(0)}
            temp = args.output / 'results.json.tmp'
            temp.write_text(json.dumps(progress, indent=2) + '\n', encoding='utf-8')
            temp.replace(args.output / 'results.json')
            print(f'Finished {args.interface}/{source}/{name} {elapsed:.1f}s LPIPS {row["lpips"]:.6f}', flush=True)


if __name__ == '__main__':
    main()
