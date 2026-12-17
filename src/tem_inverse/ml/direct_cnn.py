"""Direct CNN: standardised log Fourier magnitude of the image in, (f, u, v) in nm out.

The network and the spectrum are the research code without numerical change. The model sees the image
only: no template, mask, fit or dose. Output is raw (f, u, v); nothing is clipped here.
"""

import math
from functools import cache

import numpy as np
import torch
from torch import nn

from ..part_a import check_image, to_physical
from .checkpoints import checked_path

N = 224


def _block(c_in: int, c_out: int, kernel: int = 3) -> list[nn.Module]:
    return [
        nn.Conv2d(c_in, c_out, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
    ]


class DirectCNN(nn.Module):
    """Unbounded regression of (f, u, v). The target statistics are buffers set before training."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(  # 224 x 112 -> 112 x 56
            nn.Conv2d(1, 32, 7, stride=2, padding=3, bias=False), nn.BatchNorm2d(32), nn.ReLU()
        )
        self.features = nn.Sequential(
            *_block(32, 64),
            *_block(64, 64),
            nn.MaxPool2d(2),  # 56 x 28
            *_block(64, 128),
            *_block(128, 128),
            nn.MaxPool2d(2),  # 28 x 14
            *_block(128, 192),
            *_block(192, 192),
            nn.MaxPool2d(2),  # 14 x 7
            *_block(192, 32, kernel=1),
        )
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(32 * 14 * 7, 256), nn.ReLU(), nn.Dropout(0.1))
        self.out = nn.Linear(256, 3)
        self.register_buffer("target_mean", torch.zeros(3))
        self.register_buffer("target_std", torch.ones(3))

    def set_target_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.target_mean.copy_(mean)
        self.target_std.copy_(std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(self.features(self.stem(x)))
        with torch.autocast(device_type=x.device.type, enabled=False):  # last layer in float32
            z = self.out(h.float())
        return z * self.target_std + self.target_mean


def _window(device) -> torch.Tensor:
    hann = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(N, dtype=torch.float64) / N)
    window = torch.outer(hann, hann)
    return (window / window.pow(2).mean().sqrt()).to(torch.float32).to(device)


def log_magnitude(images: torch.Tensor) -> torch.Tensor:
    """[B, 224, 224] float32 -> [B, 224, 112]: rows ky = -112..111, columns kx = 0..111.

    The image is divided by its mean, so a constant factor changes nothing; each result has
    zero mean.
    """
    if images.dtype != torch.float32:
        raise TypeError(f"spectra are computed in float32, got {images.dtype}")
    if torch.is_autocast_enabled(images.device.type):
        raise RuntimeError("compute spectra outside autocast")
    x = (images / images.mean(dim=(1, 2), keepdim=True) - 1) * _window(images.device)
    f = torch.fft.rfft2(x, norm="ortho")
    f = torch.fft.fftshift(f, dim=-2)[..., :112]
    out = 0.5 * torch.log(f.real**2 + f.imag**2 + 1e-8)
    return out - out.mean(dim=(1, 2), keepdim=True)


@cache
def _load(models_dir):
    """Network, spectrum mean and spectrum standard deviation from the checked bundle."""
    bundle = torch.load(
        checked_path("direct_cnn_seed1.pt", models_dir), map_location="cpu", weights_only=True
    )
    tensors = dict(bundle["tensors"])
    mean, std = tensors.pop("spec_mean"), tensors.pop("spec_std")
    with torch.random.fork_rng(devices=[]):  # the global random state is left as it was
        net = DirectCNN()
    net.load_state_dict(tensors)
    return net.eval(), mean, std


@torch.no_grad()
def predict_raw(images, models_dir=None, batch=64):
    """Raw (f, u, v) float64 [N, 3] from images [N, 224, 224]."""
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (N, N):
        raise ValueError(f"images must be [N, {N}, {N}], got {images.shape}")
    net, mean, std = _load(models_dir)
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(np.array(images[i : i + batch], dtype=np.float32))
        out.append(net(((log_magnitude(x) - mean) / std)[:, None]).double())
    return torch.cat(out).numpy()


def predict(images, models_dir=None, batch=64):
    """One LensEstimate per image."""
    for image in images:
        check_image(image)
    return [to_physical(*row) for row in predict_raw(images, models_dir, batch)]
