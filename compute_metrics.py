"""
Metric computation utilities (MSE, PSNR, SSIM, LPIPS).

Can be run standalone:
    python compute_metrics.py --dir_real <gt_folder> --dir_gen <pred_folder> \
                              --out_csv <metrics.csv>
"""

import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import piq


def load_images_from_folder(folder, for_lpips=False):
    """Load all PNG images in `folder` as a stacked tensor."""
    images = []
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".png"):
            continue
        path = os.path.join(folder, filename)
        img = Image.open(path).convert("L")
        img = np.array(img).astype(np.float32) / 255.0
        img = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)
        if for_lpips:
            # LPIPS expects 3 channels
            img = img.repeat(3, 1, 1)
        images.append(img)
    return torch.stack(images)


def mse_metric(img1, img2):
    return F.mse_loss(img1, img2).item()


def psnr_metric(img1, img2):
    mse = F.mse_loss(img1, img2).item()
    if mse == 0:
        return float("inf")
    return 10 * np.log10(1.0 / mse)


def compute_metrics_and_save(dir_real, dir_gen, out_csv=None, use_lpips=True):
    """Compute per-image metrics and save them to a CSV file."""
    imgs_real = load_images_from_folder(dir_real, for_lpips=use_lpips)
    imgs_gen = load_images_from_folder(dir_gen, for_lpips=use_lpips)
    assert imgs_real.shape == imgs_gen.shape, (
        "The two folders must contain the same number of images "
        "with matching shapes."
    )

    filenames = sorted(
        f for f in os.listdir(dir_real) if f.endswith(".png")
    )

    lpips_model = None
    if use_lpips:
        import lpips as lpips_lib
        lpips_model = lpips_lib.LPIPS(net="alex")

    rows = []
    for name, real, gen in zip(filenames, imgs_real, imgs_gen):
        real_b, gen_b = real.unsqueeze(0), gen.unsqueeze(0)

        mse_val = mse_metric(real_b, gen_b)
        psnr_val = psnr_metric(real_b, gen_b)
        ssim_val = piq.ssim(gen_b, real_b, data_range=1.0).item()

        row = {"image": name, "MSE": mse_val, "PSNR": psnr_val, "SSIM": ssim_val}
        if use_lpips:
            lpips_val = lpips_model(gen_b * 2 - 1, real_b * 2 - 1).item()
            row["LPIPS"] = lpips_val

        print(
            f"[{name}] MSE={mse_val:.4f} PSNR={psnr_val:.2f} "
            f"SSIM={ssim_val:.4f}"
            + (f" LPIPS={row['LPIPS']:.4f}" if use_lpips else "")
        )
        rows.append(row)

    # Summary
    keys = ["MSE", "PSNR", "SSIM"] + (["LPIPS"] if use_lpips else [])
    print("\n=== Summary ===")
    summary = {}
    for k in keys:
        arr = np.array([r[k] for r in rows])
        summary[k + "_mean"] = float(arr.mean())
        summary[k + "_std"] = float(arr.std())
        print(f"{k}_mean: {summary[k + '_mean']:.6f}")
        print(f"{k}_std:  {summary[k + '_std']:.6f}")

    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            fieldnames = ["image"] + keys
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
            # Summary rows
            writer.writerow(
                {"image": "MEAN", **{k: summary[k + "_mean"] for k in keys}}
            )
            writer.writerow(
                {"image": "STD", **{k: summary[k + "_std"] for k in keys}}
            )
        print(f"\nSaved to {out_csv}")

    return rows, summary


def main():
    parser = argparse.ArgumentParser(description="Compute reconstruction metrics.")
    parser.add_argument("--dir_real", required=True,
                        help="Folder of ground-truth images.")
    parser.add_argument("--dir_gen", required=True,
                        help="Folder of generated images.")
    parser.add_argument("--out_csv", default=None,
                        help="Path to save per-image metrics as CSV.")
    parser.add_argument("--no_lpips", action="store_true",
                        help="Skip LPIPS computation.")
    args = parser.parse_args()

    compute_metrics_and_save(
        dir_real=args.dir_real,
        dir_gen=args.dir_gen,
        out_csv=args.out_csv,
        use_lpips=not args.no_lpips,
    )


if __name__ == "__main__":
    main()
