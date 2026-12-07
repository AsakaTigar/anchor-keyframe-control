"""Auditable CogVideoX-5B interior-slot intervention; not yet GPU-qualified.

For the unpadded CogVideoX 5B temporal layout only. The native first-frame
condition is relocated, not replicated. The all-on relocated condition is the
interior reference; it is not the stock first-frame I2V baseline.
"""
from dataclasses import dataclass
import numpy as np


def symmetric_design(T, m, eps=0.1, center=0.5, seed=2027):
    if T < 3 or m < 1 or not (0 < eps <= min(center, 1-center)):
        raise ValueError("probe must lie strictly within the feasible schedule box")
    v = np.random.default_rng(seed).choice([-1., 1.], size=(T,m))
    base = np.full(T, center, dtype=float)
    plus, minus = base[:,None]+eps*v, base[:,None]-eps*v
    if not np.allclose((plus-minus)/(2*eps),v):
        raise AssertionError("invalid paired design")
    return v, plus, minus


def interior_slot(p, frames, factor):
    if not (factor > 0 and 0 < p < frames-1 and p % factor == 0
            and (frames-1) % factor == 0):
        raise ValueError("unsupported interior frame or latent geometry")
    return p//factor, (frames-1)//factor+1


def relocate_condition(x, p, frames, factor):
    """x: [B,F,C,H,W]; rejects unexpected nonzero condition slots."""
    slot, n = interior_slot(p, frames, factor)
    if x.ndim != 5 or x.shape[1] != n:
        raise ValueError("unsupported condition tensor shape")
    if bool((x[:,1:] != 0).any()):
        raise ValueError("expected exactly one boundary condition slot")
    y = x*0
    y[:,slot:slot+1] = x[:,:1]
    return y


@dataclass
class InteriorContract:
    pipe: object
    p: int
    frames: int
    steps: int

    def __post_init__(self):
        import torch
        self.torch = torch
        if getattr(self.pipe.transformer.config, "patch_size_t", None) is not None:
            raise ValueError("temporal patch padding not qualified")
        self.factor = self.pipe.vae_scale_factor_temporal
        self.slot, self.n = interior_slot(self.p, self.frames, self.factor)
        self.original_prepare = self.pipe.prepare_latents
        self.gamma = np.ones(self.steps)
        self.calls = 0
        self.prepares = 0
        def prepare(*args, **kwargs):
            latents, image_latents = self.original_prepare(*args, **kwargs)
            self.prepares += 1
            return latents, relocate_condition(image_latents,self.p,self.frames,self.factor)
        def prehook(module, args, kwargs):
            args = tuple(args)
            positional = "hidden_states" not in kwargs
            h = args[0] if positional else kwargs["hidden_states"]
            if self.calls >= self.steps or h.ndim != 5:
                raise RuntimeError("unexpected denoising call count or layout")
            c = module.config.in_channels // 2
            if h.shape[2] != 2*c or h.shape[1] != self.n:
                raise RuntimeError("unexpected concat layout")
            g = float(self.gamma[self.calls])
            self.calls += 1
            if g != 1.0:
                h = self.torch.cat((h[:,:,:c], h[:,:,c:]*g), dim=2)
                if positional:
                    args = (h, *args[1:])
                else:
                    kwargs = dict(kwargs, hidden_states=h)
            return args, kwargs
        self.pipe.prepare_latents = prepare
        self.handle = self.pipe.transformer.register_forward_pre_hook(prehook, with_kwargs=True)

    def begin(self,gamma):
        g = np.asarray(gamma,dtype=float)
        if g.shape != (self.steps,) or not np.isfinite(g).all() or (g<0).any() or (g>1).any():
            raise ValueError("invalid schedule")
        self.gamma=g.copy()
        self.calls=self.prepares=0

    def verify(self):
        if self.prepares != 1 or self.calls != self.steps:
            raise RuntimeError(f"hook mismatch: {self.prepares} prepares, {self.calls} steps")

    def close(self):
        self.pipe.prepare_latents=self.original_prepare
        self.handle.remove()
