"""
Training entry point for the Conditional DDPM on paired fUS-ULM data.

Default configuration corresponds to the reference reported in the paper:
patch size 128 on 512x512 images, with edge-aware loss (lambda_edge=0.2),
100k training steps, batch size 16 with gradient accumulation of 2.
"""

from denoising_diffusion_pytorch import Unet, GaussianDiffusion, Trainer


def main():
    model = Unet(
        dim=32,
        channels=1,
        image_condition=True,
        cond_channels=3,
        dim_mults=(1, 2, 4),
        flash_attn=False,
    )

    diffusion = GaussianDiffusion(
        model,
        auto_normalize=False,
        image_size=128,
        objective='pred_x0',
        timesteps=1000,
        sampling_timesteps=1000,
    )
    # Edge-aware loss weight
    diffusion.lambda_edge = 0.2

    trainer = Trainer(
        diffusion,
        folder='data/ulm_512_train_grayscale',
        cond_folder='data/fus_512_train_grayscale',
        train_batch_size=16,
        gradient_accumulate_every=2,
        train_lr=8e-4,
        train_num_steps=100000,
        save_and_sample_every=1000,
        ema_decay=0.995,
        amp=True,
        calculate_fid=False,
        results_folder='./results',
    )

    trainer.train()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
