# ULM-Guided Generative Learning for fUS

Official implementation of **"Improving Spatial Resolution in Functional Ultrasound through ULM-Guided Generative Learning"** (MIDL 2027).

This repository contains the code for a Conditional Denoising Diffusion Probabilistic Model (DDPM) adapted to the problem of enhancing the spatial resolution of functional ultrasound (fUS) images, supervised by paired Ultrasound Localization Microscopy (ULM) data under extreme data scarcity (35 paired samples).

## Overview

Our method combines three design choices tailored to the paired fUS-ULM super-resolution setting:
- **Patch-based training** to compensate for the limited number of paired samples
- **Positional embedding** to preserve global spatial coherence across patches
- **Edge-aware loss** to enforce fidelity to fine vascular boundaries

The implementation is built on top of the [`denoising-diffusion-pytorch`](https://github.com/lucidrains/denoising-diffusion-pytorch) framework by [lucidrains](https://github.com/lucidrains), extended to support channel-wise fUS conditioning and the edge-aware loss.

## Installation

```bash
git clone https://github.com/<your-user>/fus-to-ulm-diffusion.git
cd fus-to-ulm-diffusion
pip install -r requirements.txt
```

Tested with Python 3.9, PyTorch 2.2.2, CUDA 12.1.

## Dataset

The paired fUS-ULM dataset used in this work is described in [Sebia et al., 2025](https://doi.org/10.1016/j.compbiomed.2025.110377). Please contact the authors for data access.

Expected folder structure:

```
data/
├── fus_512_train_grayscale/
├── ulm_512_train_grayscale/
├── fus_512_validate_grayscale/
├── ulm_512_validate_grayscale/
├── fus_512_test_grayscale/
└── ulm_512_test_grayscale/
```

## Training

```bash
python main.py
```

Default configuration (as reported in the paper):
- Patch size: 128×128
- Image size: 512×512
- Timesteps: 1000
- Edge-aware loss weight: λ_edge = 0.2
- Training steps: 100,000
- Batch size: 16, gradient accumulation: 2

## Evaluation

```bash
python test_ddpm.py \
    --cond_dir data/fus_512_test_grayscale \
    --target_dir data/ulm_512_test_grayscale \
    --ckpt 100 \
    --out_dir reconstruction \
    --results_folder ./results \
    --patch_size 128 \
    --full_height 512 \
    --full_width 512 \
    --overlap 0.5 \
    --metrics_csv results/metrics.csv
```

This performs sliding-window reconstruction on the test images and computes MSE, PSNR, SSIM and LPIPS metrics.

## Repository structure

```
.
├── main.py                              # Training entry point
├── test_ddpm.py                         # Evaluation entry point
├── utils.py                             # Reconstruction utilities
├── compute_metrics.py                   # Metric computation
├── reconstruct_images_from_patches.py   # Reconstruct full images from patches
├── patch_overlapping_visualization.py   # Visualize patch continuity
├── images_overlapping_visualisation.py  # Visualize prediction/GT overlap
├── train_ddpm.sh                        # Training SGE script (template)
├── test_ddpm.sh                         # Evaluation SGE script (template)
└── denoising_diffusion_pytorch/         # Core model code
```

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{sebia2027improving,
  title={Improving Spatial Resolution in Functional Ultrasound through ULM-Guided Generative Learning},
  author={Sebia, Hana and Guyet, Thomas and Kim, Seunghoi and Alexander, Daniel and Berry, Hugues and Vidal, Benjamin},
  booktitle={Medical Imaging with Deep Learning (MIDL)},
  year={2027}
}
```

This implementation builds on the [`denoising-diffusion-pytorch`](https://github.com/lucidrains/denoising-diffusion-pytorch) framework:

```bibtex
@misc{wang_denoising_diffusion,
  author={Wang, Phil},
  title={denoising-diffusion-pytorch},
  howpublished={\url{https://github.com/lucidrains/denoising-diffusion-pytorch}}
}
```

## Acknowledgments

This work was carried out within the framework of the [Inria London Programme](https://london.inria.fr), a joint collaboration between Inria and University College London. Computations were performed on Jean-Zay (IDRIS/GENCI) and on the UCL HPC platform, accessed through the [Hawkes Institute](https://www.ucl.ac.uk/hawkes-institute/).

## License

MIT License. See [LICENSE](LICENSE) for details.
