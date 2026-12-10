from torchvision.utils import save_image
from PIL import Image
from pathlib import Path
from torchvision import transforms as T
import torch
import numpy as np
from tqdm import tqdm


def reconstruct_image_from_patches(patches, original_size, patch_size, crop_margin=None):
    """
    Reconstructs a full grayscale image from predicted patches.
    All computations are done in [-1,1], conversion to [0,255] happens later.

    Args:
        patches (list): List of tuples (top, left, patch_tensor in [-1,1])
        original_size (tuple): (height, width) of the original image
        patch_size (int): Size of square patches
        crop_margin (int): Pixels to crop from each patch border (default = patch_size // 4)
    """
    height, width = original_size
    if crop_margin is None:
        crop_margin = patch_size // 4

    # Reconstruction buffers in float32
    reconstructed = np.zeros((height, width), dtype=np.float32)
    normalization_mask = np.zeros((height, width), dtype=np.float32)

    for top, left, patch_tensor in patches:
        # Convert predicted patch [1,1,H,W] → numpy [H,W], stays in [-1,1]
        patch = patch_tensor.squeeze().detach().cpu().numpy().astype(np.float32)
        h, w = patch.shape

        # Crop indices inside the patch
        crop_t, crop_b = crop_margin, h - crop_margin
        crop_l, crop_r = crop_margin, w - crop_margin

        # Avoid cropping at borders
        if top == 0:
            crop_t = 0
        if top + h >= height:
            crop_b = h
        if left == 0:
            crop_l = 0
        if left + w >= width:
            crop_r = w

        patch_cropped = patch[crop_t:crop_b, crop_l:crop_r]

        # Place the cropped patch in the reconstructed image
        i_start = top + crop_t
        j_start = left + crop_l
        i_end = top + crop_b
        j_end = left + crop_r

        reconstructed[i_start:i_end, j_start:j_end] += patch_cropped
        normalization_mask[i_start:i_end, j_start:j_end] += 1

    # Normalize overlapping regions
    normalization_mask[normalization_mask == 0] = 1
    reconstructed /= normalization_mask  # stays in [-1,1]

    return reconstructed  # still in [-1,1]


def predict_patches_from_directory(model, cond_dir, out_dir, full_height=512, full_width=512):
    cond_dir = Path(cond_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    transform = T.Compose([
        T.ToTensor(),
        T.Lambda(lambda x: x * 2 - 1)

    ])

    device = next(model.parameters()).device
    image_paths = sorted([p for p in cond_dir.glob("*") if p.suffix.lower() in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]])

    for cond_path in tqdm(image_paths, desc="Generating images"):
        try:
            # Extract y and x from filename
            name = cond_path.stem  # ex: ABC_52_114
            parts = name.split('_')
            if len(parts) < 3:
                raise ValueError(f"Filename {name} doesn't follow expected format <code>_<y>_<x>.png")

            y = int(parts[-1])
            x = int(parts[-2])

            # Normalize positions
            y_norm = y / full_height
            x_norm = x / full_width

            # Load image
            img = Image.open(cond_path).convert("L")
            cond_tensor = transform(img).unsqueeze(0).to(device)  # shape: [1, 3, H, W]

            _, _, H, W = cond_tensor.shape

            # Create position encoding
            y_pos = torch.full((1, 1, H, W), y_norm, device=device)
            x_pos = torch.full((1, 1, H, W), x_norm, device=device)
            pos_encoding = torch.cat([y_pos, x_pos], dim=1)  # shape: [1, 2, H, W]

            cond_tensor = torch.cat([cond_tensor, pos_encoding], dim=1)  # final shape: [1, 5, H, W]

            with torch.no_grad():
                sample = model.sample(batch_size=1, image_cond=cond_tensor)

            out_path = out_dir / cond_path.name
            save_image(sample, out_path)

        except Exception as e:
            print(f"Error with {cond_path.name}: {e}")


def generate_prediction_for_whole_images_based_on_patching(model, cond_dir, out_dir,
                                        full_height=512, full_width=512,
                                        patch_size=128, overlap=0.5):
    cond_dir = Path(cond_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Preprocessing transformations
    transform = T.Compose([
        #T.Resize((full_height, full_width)),  # Resize all images to 512x512
        T.ToTensor(),
        T.Lambda(lambda x: x * 2 - 1)  # Normalize to [-1, 1]
    ])

    device = next(model.parameters()).device
    image_paths = sorted([p for p in cond_dir.glob("*") if p.suffix.lower() in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]])
    stride = int(patch_size * (1 - overlap))

    for cond_path in tqdm(image_paths, desc="Generating reconstructed images"):
        try:
            # Load and preprocess the image
            img = Image.open(cond_path).convert("L")
            img = transform(img).unsqueeze(0).to(device)  # [1,1,512,512]
            _, _, H, W = img.shape

            predicted_patches = []

            # Create sub-folder for patches of this image
            img_patch_dir = out_dir / cond_path.stem
            img_patch_dir.mkdir(parents=True, exist_ok=True)

            # Slide over the image and process all patches
            for top in range(0, H - patch_size + 1, stride):
                for left in range(0, W - patch_size + 1, stride):
                    # Extract image patch
                    cond_patch = img[:, :, top:top + patch_size, left:left + patch_size]  # [1,1,128,128]

                    # Create absolute positional encoding for the patch
                    y_pos = torch.full(
                        (1, 1, patch_size, patch_size),
                        top / H,
                        device=device
                    )
                    x_pos = torch.full(
                        (1, 1, patch_size, patch_size),
                        left / W,
                        device=device
                    )
                    pos_encoding = torch.cat([y_pos, x_pos], dim=1)  # [1,2,128,128]
                    cond_patch = torch.cat([cond_patch, pos_encoding], dim=1)  # [1,3,128,128]

                    # Predict the patch using the model
                    with torch.no_grad():
                        sample = model.sample(batch_size=1, image_cond=cond_patch)

                    predicted_patches.append((top, left, sample))

                    # Convert to [0,1] for saving with torchvision
                    print(sample.max())
                    print(sample.min())
                    #patch_to_save = ((sample + 1) / 2) # stays in [0,1]

                    patch_name = f"{cond_path.stem}_{top}_{left}.png"
                    save_image(sample, img_patch_dir / patch_name)

            # Reconstruct the full image from the predicted patches
            reconstructed_img = reconstruct_image_from_patches(
                predicted_patches,
                original_size=(H, W),
                patch_size=patch_size,
                crop_margin=None
            )
            

            # Convert reconstructed image from [-1,1] to [0,255] for saving
            reconstructed_img_uint8 = (reconstructed_img * 255).clip(0, 255).astype(np.uint8)

            # Save final reconstructed image in grayscale mode
            out_path = out_dir / cond_path.name
            Image.fromarray(reconstructed_img_uint8, mode="L").save(out_path)

        except Exception as e:
            print(f"Error with {cond_path.name}: {e}")


def main():

    patches_dir = Path("reconstruction_latest/R4a-1511/")
    out_dir = Path("reconstruction_latest/R4a-1511.png")

    image_paths = sorted([p for p in patches_dir.glob("*") if p.suffix.lower() in [".png", ".jpg", ".jpeg"]])

    transform = T.Compose([
        #T.Resize((full_height, full_width)),  # Resize all images to 512x512
        T.ToTensor(),
        #T.Lambda(lambda x: x * 2 - 1)  # Normalize to [-1, 1]
    ])

    predicted_patches = []

    for patch_path in tqdm(image_paths, desc="Generating images"):
        try:
            

            name = patch_path.stem  # ex: ABC_52_114
            parts = name.split('_')
            print(name)

            top = int(parts[1])
            left = int(parts[2])

            # Load image
            img = Image.open(patch_path).convert("L")
            img = transform(img).unsqueeze(0)
            predicted_patches.append((top, left, img))
        except Exception as e:
            print(f"Error with {patch_path.name}: {e}")
   
    #Reconstruct the full image from the predicted patches
    reconstructed_img = reconstruct_image_from_patches(
        predicted_patches,
        original_size=(512, 512),
        patch_size=128,
        crop_margin=None
    )
    

    # Convert reconstructed image from [-1,1] to [0,255] for saving
    reconstructed_img_uint8 = (reconstructed_img * 255).clip(0, 255).astype(np.uint8)

    # Save final reconstructed image in grayscale mode
    Image.fromarray(reconstructed_img_uint8, mode="L").save(out_dir)

if __name__ == "__main__":
    main()
