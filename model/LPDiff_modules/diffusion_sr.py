"""
RCDM with Encoder for Super-Resolution
Architecture:
    LR → Encoder (upsample) → ψ (condition)
    Residual: x₀ = HR - ψ
    RCDM: Diffusion on residual with ψ as condition
    Output: HR = x₀ + ψ
"""

import math
import torch
from torch import nn
import torch.nn.functional as F
from inspect import isfunction
from functools import partial
import numpy as np
from tqdm import tqdm


def _warmup_beta(linear_start, linear_end, n_timestep, warmup_frac):
    betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    warmup_time = int(n_timestep * warmup_frac)
    betas[:warmup_time] = np.linspace(
        linear_start, linear_end, warmup_time, dtype=np.float64)
    return betas


def make_beta_schedule(schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
    if schedule == 'quad':
        betas = np.linspace(linear_start ** 0.5, linear_end ** 0.5,
                            n_timestep, dtype=np.float64) ** 2
    elif schedule == 'linear':
        betas = np.linspace(linear_start, linear_end,
                            n_timestep, dtype=np.float64)
    elif schedule == 'warmup10':
        betas = _warmup_beta(linear_start, linear_end, n_timestep, 0.1)
    elif schedule == 'warmup50':
        betas = _warmup_beta(linear_start, linear_end, n_timestep, 0.5)
    elif schedule == 'const':
        betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    elif schedule == 'jsd':
        betas = 1. / np.linspace(n_timestep, 1, n_timestep, dtype=np.float64)
    elif schedule == "cosine":
        timesteps = (
            torch.arange(n_timestep + 1, dtype=torch.float64) /
            n_timestep + cosine_s
        )
        alphas = timesteps / (1 + cosine_s) * math.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = betas.clamp(max=0.999)
    else:
        raise NotImplementedError(schedule)
    return betas


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


class ResBlock(nn.Module):
    """Residual block for Encoder"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        
        if in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.skip = nn.Identity()
    
    def forward(self, x):
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.relu(h + self.skip(x))


class SREncoder(nn.Module):
    """
    Encoder for Super-Resolution
    Upsamples LR image and extracts features to use as condition ψ
    
    Input: LR image (B, 3, H_lr, W_lr)
    Output: ψ (B, 3, H_hr, W_hr) - same size as HR
    """
    def __init__(self, in_channels=3, mid_channels=64, out_channels=3, scale_factor=2):
        super().__init__()
        
        self.scale_factor = scale_factor
        
        # Initial feature extraction
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, 1, 1),
            nn.ReLU(inplace=True)
        )
        
        # Residual blocks
        self.body = nn.Sequential(
            ResBlock(mid_channels, mid_channels),
            ResBlock(mid_channels, mid_channels),
            ResBlock(mid_channels, mid_channels),
            ResBlock(mid_channels, mid_channels)
        )
        
        # Upsampling (using pixel shuffle for better quality)
        if scale_factor == 2:
            self.upsample = nn.Sequential(
                nn.Conv2d(mid_channels, mid_channels * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.ReLU(inplace=True)
            )
        elif scale_factor == 4:
            self.upsample = nn.Sequential(
                nn.Conv2d(mid_channels, mid_channels * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels, mid_channels * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.ReLU(inplace=True)
            )
        else:
            # Fallback to bilinear
            self.upsample = nn.Sequential(
                nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False),
                nn.Conv2d(mid_channels, mid_channels, 3, 1, 1),
                nn.ReLU(inplace=True)
            )
        
        # Final projection to image space
        self.tail = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, 3, 1, 1)
        )
    
    def forward(self, x, target_size=None):
        """
        Args:
            x: LR image (B, 3, H_lr, W_lr)
            target_size: (H_hr, W_hr) optional, for exact size matching
        """
        h = self.head(x)
        h = self.body(h) + h  # Global residual
        h = self.upsample(h)
        out = self.tail(h)
        
        # Resize to exact target size if needed
        if target_size is not None:
            out = F.interpolate(out, size=target_size, mode='bilinear', align_corners=False)
        
        return out


class GaussianDiffusionWithEncoder(nn.Module):
    """
    RCDM with Encoder for Super-Resolution
    
    Architecture:
        LR → Encoder → ψ (condition, upsampled to HR size)
        x₀ = HR - ψ (residual)
        RCDM learns to generate x₀ conditioned on ψ
        HR_pred = x₀ + ψ
    """

    def __init__(
            self,
            denoise_fn,
            encoder,
            image_size,
            channels=3,
            loss_type='l1',
            conditional=True,
            schedule_opt=None
    ):
        super().__init__()
        self.channels = channels
        self.image_size = image_size
        self.denoise_fn = denoise_fn  # U-Net
        self.encoder = encoder  # SR Encoder
        self.loss_type = loss_type
        self.conditional = conditional

    def set_loss(self, device):
        if self.loss_type == 'l1':
            self.loss_func = nn.L1Loss(reduction='sum').to(device)
        elif self.loss_type == 'l2':
            self.loss_func = nn.MSELoss(reduction='sum').to(device)
        else:
            raise NotImplementedError()

    def set_new_noise_schedule(self, schedule_opt, device):
        to_torch = partial(torch.tensor, dtype=torch.float32, device=device)

        betas = make_beta_schedule(
            schedule=schedule_opt['schedule'],
            n_timestep=schedule_opt['n_timestep'],
            linear_start=schedule_opt['linear_start'],
            linear_end=schedule_opt['linear_end'])
        betas = betas.detach().cpu().numpy() if isinstance(
            betas, torch.Tensor) else betas
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod_prev = np.sqrt(
            np.append(1., alphas_cumprod))

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))

        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('log_one_minus_alphas_cumprod', to_torch(np.log(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', to_torch(posterior_variance))
        self.register_buffer('posterior_log_variance_clipped', 
                             to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', 
                             to_torch(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', 
                             to_torch((1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

    def predict_start_from_noise(self, x_t, t, noise):
        return self.sqrt_recip_alphas_cumprod[t] * x_t - \
               self.sqrt_recipm1_alphas_cumprod[t] * noise

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = self.posterior_mean_coef1[t] * x_start + \
                         self.posterior_mean_coef2[t] * x_t
        posterior_log_variance_clipped = self.posterior_log_variance_clipped[t]
        return posterior_mean, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, clip_denoised: bool, condition_x=None):
        batch_size = x.shape[0]
        noise_level = torch.FloatTensor(
            [self.sqrt_alphas_cumprod_prev[t + 1]]).repeat(batch_size, 1).to(x.device)
        if condition_x is not None:
            x_recon = self.predict_start_from_noise(
                x, t=t, noise=self.denoise_fn(torch.cat([condition_x, x], dim=1), noise_level))
        else:
            x_recon = self.predict_start_from_noise(
                x, t=t, noise=self.denoise_fn(x, noise_level))

        if clip_denoised:
            x_recon.clamp_(-1., 1.)

        model_mean, posterior_log_variance = self.q_posterior(
            x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, t, clip_denoised=True, condition_x=None):
        model_mean, model_log_variance = self.p_mean_variance(
            x=x, t=t, clip_denoised=clip_denoised, condition_x=condition_x)
        noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        return model_mean + noise * (0.5 * model_log_variance).exp()

    @torch.no_grad()
    def p_sample_loop(self, condition, continous=False):
        """
        Sampling loop for inference
        Args:
            condition: ψ from encoder (B, 3, H, W)
        """
        device = self.betas.device
        sample_inter = (1 | (self.num_timesteps // 10))
        
        shape = condition.shape
        img = torch.randn(shape, device=device)
        ret_img = condition
        
        for i in tqdm(reversed(range(0, self.num_timesteps)), 
                      desc='sampling loop time step', total=self.num_timesteps):
            img = self.p_sample(img, i, condition_x=condition)
            if i % sample_inter == 0:
                ret_img = torch.cat([ret_img, img], dim=0)
        
        if continous:
            return ret_img + condition
        else:
            return ret_img[-1] + condition  # x₀ + ψ

    @torch.no_grad()
    def super_resolution(self, lr, target_size, continous=False):
        """
        Super-resolution inference
        Args:
            lr: Low-resolution image (B, 3, H_lr, W_lr)
            target_size: (H_hr, W_hr)
        Returns:
            HR image (B, 3, H_hr, W_hr)
        """
        # Get condition from encoder
        psi = self.encoder(lr, target_size=target_size)
        
        # Sample residual and add condition
        return self.p_sample_loop(psi, continous)

    def q_sample(self, x_start, continuous_sqrt_alpha_cumprod, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        return (
            continuous_sqrt_alpha_cumprod * x_start +
            (1 - continuous_sqrt_alpha_cumprod ** 2).sqrt() * noise
        )

    def p_losses(self, x_in, noise=None):
        """
        Training loss computation
        
        x_in: dict with 'LR' and 'HR' keys
        """
        lr = x_in['LR']  # (B, 3, H_lr, W_lr) or already resized
        hr = x_in['HR']  # (B, 3, H_hr, W_hr)
        
        # Get condition from encoder
        # Encoder upsamples and outputs same size as HR
        target_size = (hr.shape[2], hr.shape[3])
        psi = self.encoder(lr, target_size=target_size)
        
        # Compute residual: what the diffusion model needs to learn
        x_start = hr - psi
        
        [b, c, h, w] = x_start.shape
        t = np.random.randint(1, self.num_timesteps + 1)
        continuous_sqrt_alpha_cumprod = torch.FloatTensor(
            np.random.uniform(
                self.sqrt_alphas_cumprod_prev[t - 1],
                self.sqrt_alphas_cumprod_prev[t],
                size=b
            )
        ).to(x_start.device)
        continuous_sqrt_alpha_cumprod = continuous_sqrt_alpha_cumprod.view(b, -1)

        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(
            x_start=x_start,
            continuous_sqrt_alpha_cumprod=continuous_sqrt_alpha_cumprod.view(-1, 1, 1, 1), 
            noise=noise)

        # U-Net predicts noise, conditioned on ψ
        if self.conditional:
            x_recon = self.denoise_fn(
                torch.cat([psi, x_noisy], dim=1),  # [condition, noisy_residual]
                continuous_sqrt_alpha_cumprod)
        else:
            x_recon = self.denoise_fn(x_noisy, continuous_sqrt_alpha_cumprod)

        loss = self.loss_func(noise, x_recon)
        return loss

    def forward(self, x, *args, **kwargs):
        return self.p_losses(x, *args, **kwargs)


if __name__ == '__main__':
    # Test
    from unet import UNet
    
    encoder = SREncoder(in_channels=3, mid_channels=64, out_channels=3, scale_factor=2)
    unet = UNet(in_channel=6, out_channel=3, inner_channel=64, 
                norm_groups=32, channel_mults=(1, 2, 4, 8, 8),
                attn_res=(16,), res_blocks=2, dropout=0.1, image_size=128)
    
    model = GaussianDiffusionWithEncoder(
        denoise_fn=unet,
        encoder=encoder,
        image_size=128,
        channels=3,
        loss_type='l1',
        conditional=True
    )
    
    print(f"Encoder params: {sum(p.numel() for p in encoder.parameters()):,}")
    print(f"U-Net params: {sum(p.numel() for p in unet.parameters()):,}")
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
