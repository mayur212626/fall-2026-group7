# SynthAug-Bench

**When do diffusion-generated images help few-shot image classifiers?**

SynthAug-Bench is a reproducible benchmark of when generated training images help image classifiers, compared with conventional augmentation at matched training cost. ResNet-50, ViT-B/16 and ConvNeXt-T are trained from ImageNet weights and from random initialization on CIFAR-100 with 5 to 50 images per class (and the full set), then the study is repeated on Flowers-102 (fine-grained) and HAM10000 (medical). Four generated sets (Stable Diffusion 1.5 class prompts, LoRA-adapted Stable Diffusion, Stable Diffusion img2img and StyleGAN2-ADA) are compared with six conventional augmentations (RandAugment, TrivialAugment, AutoAugment, AugMix, Mixup, CutMix). Every comparison is paired over three to five training seeds, and the test set is scored once per run.

Data Science Capstone (DATS 6501), The George Washington University, Fall 2026. Advisor: Dr. Amir Jafari.

Team (two students): Mayur Patil and Manoj Kodihalli Venkatesh.

## Status

All experiments are finished and merged (technical freeze, 2026-11-22): 2,968 training runs, at least 916 GPU hours, 365 unit tests in CI.

- Stage 1: CIFAR-100, real-only, RandAugment, class-prompt, LoRA and img2img images, class-prompt images with RandAugment, SD-only training, both initializations, test set scored.
- Stage 2: stronger and stacked conventional augmentation, mixing ratios, ConvNeXt-T, the StyleGAN2-ADA set, ensembles, generated-set quality (FID, precision, recall) against usefulness.
- Stage 3: Flowers-102 and HAM10000 (balanced accuracy), class-prompt and LoRA images, with a memorization check of every LoRA pool before training.
- Main result: generated images help pretrained classifiers and add to conventional augmentation, but lose to it from random initialization, and on Flowers-102 and HAM10000 they do not beat the best conventional augmentation.
- Paper: written, all sections ([research_paper/Latex](research_paper/Latex)); report in [reports/Latex_report](reports/Latex_report); weekly progress in [reports/Progress_Report](reports/Progress_Report/Progress_Report.md).
- Next: the paper in the IJCV (Springer Nature) template and the submission, final presentation, poster and videos (due 2026-12-08).

Documentation: [setup](src/docs/setup.md), [data splits](src/docs/data-splits.md), [training and results](src/docs/training.md), [generated-image quality](src/docs/image-quality.md), [synthetic data](src/docs/synthetic-data.md), [Stage 3](src/docs/stage3.md).

## Repository layout

```
src/
  component/     classes and functions (data, models, training, evaluation)
  docs/          setup and usage documentation
  shellscripts/  run scripts
  tests/         unit tests
reports/
  Latex_report/     formal report and literature review
  Progress_Report/  working-session progress reports
research_paper/  journal paper (LaTeX and Word)
presentation/    presentation slides (PDF and PPT)
demo/            demo and project video
cookbooks/       notebooks
```

## Setup

The environment is pinned in [environment.yml](environment.yml) (Python 3.12, PyTorch 2.12 with CUDA 12.6). Instructions are in [src/docs/setup.md](src/docs/setup.md).

```bash
conda env create -f environment.yml
conda activate synthaug-bench
```

Raster images and videos are stored with Git LFS. Run `git lfs install` once before cloning or pulling.

Datasets, generated images, checkpoints and run outputs are kept outside Git (`data/`, `runs/`).
