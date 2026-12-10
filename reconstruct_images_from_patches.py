import numpy as np
from PIL import Image
from pathlib import Path
import re
from collections import defaultdict

def reconstruct_all_refs_from_patches(
    patches_dir,
    original_size,
    patch_size,
    output_dir
):
    """
    Reconstructs and saves one full image per reference, using all *_i_j.png patches
    in a directory that may contain patches from multiple refs.

    Args:
        patches_dir (str or Path): Path to the directory containing all patches
        original_size (tuple): (height, width) of the original images
        patch_size (int): Size of square patches
        output_dir (str or Path): Where to save the reconstructed images
    """
    patches_dir = Path(patches_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    patch_pattern = re.compile(r"^(.*)_(\d+)_(\d+)\.png")  # Extract ref, i, j
    patch_dict = defaultdict(list)


    # Organize all patches by their reference
    for patch_file in patches_dir.glob("*.png"):
        print(patch_file)
        match = patch_pattern.match(patch_file.name)
        if not match:
            continue
        ref, i, j = match.groups()
        i, j = int(i), int(j)
        patch_dict[ref].append((patch_file, i, j))



    # Reconstruct each image
    for ref, patches in patch_dict.items():
        print(f"Reconstructing image for ref: {ref}")
        height, width = original_size
        reconstructed = np.zeros((height, width, 3), dtype=np.float32)
        normalization_mask = np.zeros((height, width, 3), dtype=np.float32)

        for patch_file, i, j in patches:
            patch = np.array(Image.open(patch_file)).astype(np.float32)

            if patch.ndim == 2:
                patch = np.stack([patch]*3, axis=-1)

            h, w = patch.shape[:2]
            reconstructed[i:i+h, j:j+w, :] += patch
            normalization_mask[i:i+h, j:j+w, :] += 1

        normalization_mask[normalization_mask == 0] = 1
        reconstructed /= normalization_mask
        reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)

        output_path = output_dir / f"{ref}.png"
        Image.fromarray(reconstructed).save(output_path)
        print(f"✅ Saved: {output_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description="Reconstruct full images from <ref>_<i>_<j>.png patches."
    )
    parser.add_argument("--patches_dir", required=True,
                        help="Folder containing patch images named <ref>_<i>_<j>.png.")
    parser.add_argument("--output_dir", required=True,
                        help="Folder where reconstructed images will be saved.")
    parser.add_argument("--patch_size", type=int, default=128,
                        help="Patch size in pixels (default: 128).")
    parser.add_argument("--original_size", type=int, nargs=2, default=(512, 512),
                        help="Original image size as HEIGHT WIDTH (default: 512 512).")
    args = parser.parse_args()

    try:
        reconstruct_all_refs_from_patches(
            patches_dir=args.patches_dir,
            original_size=tuple(args.original_size),
            patch_size=args.patch_size,
            output_dir=args.output_dir,
        )
    except KeyboardInterrupt:
        pass
