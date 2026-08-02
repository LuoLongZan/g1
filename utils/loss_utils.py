#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp


def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()


def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()


def gaussian(window_size, sigma):
    gauss = torch.Tensor(
        [
            exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
            for x in range(window_size)
        ]
    )
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(
        _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    )
    return window


# The SSIM window is an outer product of two 1-D Gaussians, so blurring with it
# can be done as a horizontal pass followed by a vertical one: 2*K taps per
# output pixel instead of K*K.  At K=11 that is 22 instead of 121, and SSIM
# performs three such blurs per image pair, in forward and again in backward.
# The separable windows are cached per (channel, device, dtype) because
# create_window() otherwise rebuilds them on the host every single call.
_SEPARABLE_WINDOW_CACHE = {}


def get_separable_windows(window_size, channel, device, dtype):
    """Return (horizontal, vertical) 1-D Gaussian windows for grouped conv2d."""
    key = (window_size, channel, device, dtype)
    cached = _SEPARABLE_WINDOW_CACHE.get(key)
    if cached is not None:
        return cached

    g = gaussian(window_size, 1.5)
    window_x = (
        g.view(1, 1, 1, window_size)
        .expand(channel, 1, 1, window_size)
        .contiguous()
        .to(device=device, dtype=dtype)
    )
    window_y = (
        g.view(1, 1, window_size, 1)
        .expand(channel, 1, window_size, 1)
        .contiguous()
        .to(device=device, dtype=dtype)
    )
    _SEPARABLE_WINDOW_CACHE[key] = (window_x, window_y)
    return window_x, window_y


def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    )
    sigma2_sq = (
        F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    )
    sigma12 = (
        F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel)
        - mu1_mu2
    )

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def pixelwise_l1_with_mask(img1, img2, pixel_mask):
    # img1, img2: (3, H, W)
    # pixel_mask: (H, W) bool torch tensor as mask, or None when every pixel in
    # the rect is local (the "final" path), which lets the multiply be skipped.
    # only compute l1 loss for the pixels that are touched

    pixelwise_l1_loss = torch.abs((img1 - img2))
    if pixel_mask is not None:
        pixelwise_l1_loss = pixelwise_l1_loss * pixel_mask.unsqueeze(0)
    return pixelwise_l1_loss


def pixelwise_ssim_with_mask(img1, img2, pixel_mask):
    window_size = 11
    channel = img1.size(-3)
    pad = window_size // 2

    window_x, window_y = get_separable_windows(
        window_size, channel, img1.device, img1.dtype
    )

    def blur(x):
        x = F.conv2d(x, window_x, padding=(0, pad), groups=channel)
        return F.conv2d(x, window_y, padding=(pad, 0), groups=channel)

    mu1 = blur(img1)
    mu2 = blur(img2)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = blur(img1 * img1) - mu1_sq
    sigma2_sq = blur(img2 * img2) - mu2_sq
    sigma12 = blur(img1 * img2) - mu1_mu2

    C1 = 0.01**2
    C2 = 0.03**2

    pixelwise_ssim_loss = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    # In the "final" image-distribution path the mask is built with torch.ones
    # (loss_distribution.py), so the multiply is a no-op over a full tensor.
    # Skipping it also drops a (H, W) broadcast from the backward graph.
    if pixel_mask is not None:
        pixelwise_ssim_loss = pixelwise_ssim_loss * pixel_mask.unsqueeze(0)

    return pixelwise_ssim_loss
