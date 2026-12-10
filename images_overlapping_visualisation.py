import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import argparse

def visualize_prediction_vs_gt(pred_path, gt_path, output_path):
    # Charger les images en niveaux de gris normalisés [0,1]
    pred = np.array(Image.open(pred_path).convert("L"), dtype=np.float32) / 255.0
    gt = np.array(Image.open(gt_path).convert("L"), dtype=np.float32) / 255.0

    assert pred.shape == gt.shape, f"Images de tailles différentes : {pred_path} et {gt_path}"

    h, w = pred.shape
    canvas = np.zeros((h, w, 3))

    # Rouge = prédiction
    canvas[:, :, 0] = pred
    # Vert = ground truth
    canvas[:, :, 1] = gt

    # Sauvegarde
    plt.figure(figsize=(6, 6))
    plt.imshow(canvas)
    plt.title("Rouge = prédiction, Vert = ground truth, Jaune = identique")
    plt.axis("off")
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def process_all(pred_dir, gt_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    pred_files = sorted([f for f in os.listdir(pred_dir) if f.endswith(".png")])

    for f in pred_files:
        pred_path = os.path.join(pred_dir, f)
        gt_path = os.path.join(gt_dir, f)
        if not os.path.exists(gt_path):
            print(f"Attention : pas de ground truth pour {f}, ignoré.")
            continue

        output_name = os.path.splitext(f)[0] + "_overlapping.png"
        output_path = os.path.join(output_dir, output_name)

        visualize_prediction_vs_gt(pred_path, gt_path, output_path)
        print(f"Image sauvegardée : {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Superposition prédictions vs ground truth pour tout un dossier")
    parser.add_argument("pred_dir", type=str, help="Dossier contenant les images de prédiction (.png)")
    parser.add_argument("gt_dir", type=str, help="Dossier contenant les images ground truth (.png)")
    parser.add_argument("output_dir", type=str, help="Dossier où sauvegarder les résultats")
    args = parser.parse_args()

    process_all(args.pred_dir, args.gt_dir, args.output_dir)
