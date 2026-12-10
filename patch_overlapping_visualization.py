import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import argparse
import os

def visualize_overlap_color(patch1_path, patch2_path, output_path=None):
    # Charger les patchs en niveau de gris et normaliser [0,1]
    patch1 = np.array(Image.open(patch1_path).convert("L"), dtype=np.float32) / 255.0
    patch2 = np.array(Image.open(patch2_path).convert("L"), dtype=np.float32) / 255.0

    h, w = patch1.shape
    assert patch1.shape == patch2.shape, "Les deux patchs doivent avoir la même taille"

    # Largeur de l'overlap
    overlap = w // 2

    # Canevas final = w + (w - overlap) = w + w/2
    canvas_w = w + (w - overlap)
    canvas = np.zeros((h, canvas_w, 3))

    # Patch1 en rouge (positionné au début)
    canvas[:, :w, 0] = patch1

    # Patch2 en vert (collé à droite de patch1 avec overlap)
    canvas[:, w - overlap:w - overlap + w, 1] = patch2

    # Affichage
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(canvas)
    ax.set_title("Superposition (Rouge=patch1, Vert=patch2, Jaune=overlap)")
    ax.axis("off")

    # Rectangle jaune pour encadrer l'overlap
    rect = Rectangle((w - overlap, 0), overlap, h, linewidth=2,
                     edgecolor="yellow", facecolor="none")
    ax.add_patch(rect)

    # Nom de sortie auto si non fourni
    if output_path is None:
        name1 = os.path.splitext(os.path.basename(patch1_path))[0]
        name2 = os.path.splitext(os.path.basename(patch2_path))[0]
        output_dir = os.path.dirname(patch1_path)
        output_path = os.path.join(output_dir, f"{name1}_{name2}_overlapping.png")

    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"Image sauvegardée dans : {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualisation overlap 50% entre deux patchs")
    parser.add_argument("patch1", type=str, help="Chemin vers le premier patch (png/jpg)")
    parser.add_argument("patch2", type=str, help="Chemin vers le second patch (png/jpg)")
    args = parser.parse_args()

    visualize_overlap_color(args.patch1, args.patch2)
