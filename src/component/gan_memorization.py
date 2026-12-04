"""Memorization check for the StyleGAN2-ADA pool: are its images near copies of its training images?

The class-conditional StyleGAN2-ADA set is trained on the 5,000 real images of the
50-images-per-class budget only. For each generated image this check finds the distance to
its nearest training image of the same class, in two spaces: clean-fid Inception features,
and pixels (the 32x32x3 image scaled to [0, 1]). The reference is the same distance for the
held-out real training images (the full budget minus the 50-images-per-class budget), which
the generator never saw. A generator that copied its training images would put many
generated images closer to a training image than almost any held-out real image is.

The summary reports, for each space, the median distance of the generated and the held-out
images and the share of generated images below the 1st and 5th percentiles of the held-out
distances (1% and 5% would be expected if the two behaved alike), and the ten classes with
the largest share below the 1st percentile in Inception features. The figure shows the 12
generated images closest to a training image (left) next to that training image (right).

Run from the repository root, with a GPU, the CIFAR-100 data and the GAN pool:

    python -m src.component.gan_memorization

It writes memorization_check.json and memorization_closest.png to
runs/gan/stylegan2ada_b50_s0/. The numbers in the paper come from the run of 2026-11-09.
"""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

POOL = Path("data/synthetic/stylegan2ada_b50/pool.npz")
OUT = Path("runs/gan/stylegan2ada_b50_s0")
N_CLASSES = 100


def nearest_same_class(query_f: np.ndarray, query_px: np.ndarray, query_lab: np.ndarray,
                       train_f: np.ndarray, train_px: np.ndarray, train_lab: np.ndarray,
                       n_classes: int = N_CLASSES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance of each query image to its nearest training image of the same class.

    Returns the feature distance, the pixel distance (images scaled to [0, 1]) and the
    index into the training arrays of the nearest image in feature space.
    """
    feat_d, pix_d, arg = np.empty(len(query_f)), np.empty(len(query_f)), np.empty(len(query_f), int)
    for c in range(n_classes):
        q = np.where(query_lab == c)[0]
        t = np.where(train_lab == c)[0]
        d = torch.cdist(torch.from_numpy(query_f[q]).double(), torch.from_numpy(train_f[t]).double()).numpy()
        j = d.argmin(1)
        feat_d[q] = d[np.arange(len(q)), j]
        arg[q] = t[j]
        qp = query_px[q].reshape(len(q), -1).astype(np.float64) / 255
        tp = train_px[t].reshape(len(t), -1).astype(np.float64) / 255
        pix_d[q] = torch.cdist(torch.from_numpy(qp), torch.from_numpy(tp)).numpy().min(1)
    return feat_d, pix_d, arg


def summarize(g_feat: np.ndarray, g_pix: np.ndarray, h_feat: np.ndarray, h_pix: np.ndarray,
              gen_lab: np.ndarray, n_classes: int = N_CLASSES) -> dict:
    """Generated against held-out distances in both spaces, and the worst classes."""
    out = {}
    for name, g, h in (("inception", g_feat, h_feat), ("pixel", g_pix, h_pix)):
        p1, p5 = np.percentile(h, [1, 5])
        out[name] = {
            "gen_median": float(np.median(g)), "heldout_real_median": float(np.median(h)),
            "gen_share_below_real_p1": float((g < p1).mean()),
            "gen_share_below_real_p5": float((g < p5).mean()),
        }
    # per-class share below the held-out 1st percentile (Inception features), worst classes
    p1 = np.percentile(h_feat, 1)
    per_class = np.array([(g_feat[gen_lab == c] < p1).mean() for c in range(n_classes)])
    out["worst_classes_share_below_p1"] = {int(c): float(per_class[c]) for c in np.argsort(-per_class)[:10]}
    return out


def closest_grid(gen_px: np.ndarray, train_px: np.ndarray, g_feat: np.ndarray, g_arg: np.ndarray,
                 k: int = 12) -> np.ndarray:
    """The k generated images closest to a training image, each next to that image."""
    order = np.argsort(g_feat)[:k]
    sep = np.full((gen_px.shape[1], 1, 3), 255, np.uint8)
    rows = [np.concatenate([gen_px[i], sep, train_px[g_arg[i]]], 1) for i in order]
    return np.concatenate(rows, 0)


def main() -> None:
    # Data loading and features need torchvision and clean-fid; the checks above need neither.
    from cleanfid.features import build_feature_extractor

    from src.component.data import budget_indices, load_cifar100, load_manifest
    from src.component.image_quality import image_features
    from src.component.synthetic_pool import load_pool

    images, labels = load_cifar100(Path("data/cifar100"), train=True)
    labels = np.asarray(labels)
    manifest = load_manifest(Path("src/component/configs/splits/cifar100.json"))
    b50 = np.asarray(budget_indices(manifest, "50"))
    full = np.asarray(budget_indices(manifest, "full"))
    held = np.setdiff1d(full, b50)
    pool_images, pool_labels, _ = load_pool(POOL)
    pool_labels = np.asarray(pool_labels)

    device = torch.device("cuda")
    model = build_feature_extractor("clean", device, use_dataparallel=False)
    f_train = image_features(images[b50], model, device, 250)
    f_held = image_features(images[held], model, device, 250)
    f_gen = image_features(pool_images, model, device, 250)

    train_px, train_lab = images[b50], labels[b50]
    g_feat, g_pix, g_arg = nearest_same_class(f_gen, pool_images, pool_labels, f_train, train_px, train_lab)
    h_feat, h_pix, _ = nearest_same_class(f_held, images[held], labels[held], f_train, train_px, train_lab)

    out = summarize(g_feat, g_pix, h_feat, h_pix, pool_labels)
    print(json.dumps(out, indent=2))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "memorization_check.json", "w") as f:
        json.dump(out, f, indent=2)

    grid = closest_grid(pool_images, train_px, g_feat, g_arg)
    Image.fromarray(grid).resize((65 * 4, 32 * 12 * 4), Image.NEAREST).save(OUT / "memorization_closest.png")


if __name__ == "__main__":
    main()
