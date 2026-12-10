"""
Evaluation entry point for the Conditional DDPM on paired fUS-ULM data.

Performs sliding-window reconstruction on the test images, saves the
reconstructed full-size predictions, and computes reconstruction metrics
(MSE, PSNR, SSIM, LPIPS).
"""

import argparse
import torch

from denoising_diffusion_pytorch import Unet, GaussianDiffusion, Trainer
from utils import generate_prediction_for_whole_images_based_on_patching
from compute_metrics import compute_metrics_and_save


def load_model(target_dir, cond_dir, ckpt_name, patch_size, results_folder):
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
        image_size=patch_size,
        objective='pred_x0',
        timesteps=1000,
        sampling_timesteps=1000,
    )
    trainer = Trainer(
        diffusion,
        folder=target_dir,
        cond_folder=cond_dir,
        train_batch_size=16,
        train_num_steps=100000,
        save_and_sample_every=1000,
        calculate_fid=False,
        amp=True,
        results_folder=results_folder,
    )
    trainer.load(milestone=ckpt_name)
    ema_model = trainer.ema.ema_model
    ema_model.eval()
    return ema_model


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Conditional DDPM on paired fUS-ULM data."
    )
    parser.add_argument("--cond_dir", required=True,
                        help="Folder containing fUS test images.")
    parser.add_argument("--target_dir", required=True,
                        help="Folder containing ground-truth ULM test images.")
    parser.add_argument("--ckpt", required=True,
                        help="Checkpoint milestone to load (e.g. '100').")
    parser.add_argument("--out_dir", required=True,
                        help="Folder where reconstructed images will be saved.")
    parser.add_argument("--results_folder", required=True,
                        help="Folder containing the checkpoint 'model-<ckpt>.pt'.")
    parser.add_argument("--patch_size", type=int, default=128,
                        help="Patch size used at inference (default: 128).")
    parser.add_argument("--full_height", type=int, default=512,
                        help="Height of the target full-size image (default: 512).")
    parser.add_argument("--full_width", type=int, default=512,
                        help="Width of the target full-size image (default: 512).")
    parser.add_argument("--overlap", type=float, default=0.5,
                        help="Overlap ratio between adjacent patches (default: 0.5).")
    parser.add_argument("--metrics_csv", default=None,
                        help="Where to save per-image metrics as CSV.")
    parser.add_argument("--no_lpips", action="store_true",
                        help="Skip LPIPS computation.")
    args = parser.parse_args()

    print(f"Loading model from {args.results_folder}/model-{args.ckpt}.pt")
    model = load_model(
        args.target_dir, args.cond_dir, args.ckpt,
        args.patch_size, args.results_folder,
    )

    print(f"Generating predictions in {args.out_dir}")
    generate_prediction_for_whole_images_based_on_patching(
        model,
        cond_dir=args.cond_dir,
        out_dir=args.out_dir,
        full_height=args.full_height,
        full_width=args.full_width,
        patch_size=args.patch_size,
        overlap=args.overlap,
    )

    metrics_csv = args.metrics_csv or f"{args.out_dir}/metrics.csv"
    print(f"\nComputing metrics -> {metrics_csv}")
    compute_metrics_and_save(
        dir_real=args.target_dir,
        dir_gen=args.out_dir,
        out_csv=metrics_csv,
        use_lpips=not args.no_lpips,
    )


if __name__ == "__main__":
    main()
