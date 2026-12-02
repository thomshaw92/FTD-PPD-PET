"""Scans warped to the FDG-PET template (DATA/warped/<cohort>) with QC images (DATA/qc/<cohort>)."""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import ants
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("DATA", os.path.join(ROOT, "data"))
RES = os.environ.get("RESOURCES", os.path.join(ROOT, "resources"))
TEMPLATE = f"{RES}/template.nii.gz"
SEED = 20261123
N_JOBS = 4


def qc_figure(warped, template, path, title):
    w, t = warped.numpy(), template.numpy()
    c = [s // 2 for s in w.shape]
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
    for i, (img, tmp) in enumerate([(w[:, :, c[2]], t[:, :, c[2]]), (w[:, c[1], :], t[:, c[1], :]),
                                    (w[c[0], :, :], t[c[0], :, :])]):
        ax[i].imshow(np.rot90(img), cmap="gray")
        ax[i].contour(np.rot90(tmp), levels=[np.percentile(t[t > 0], 50)], colors="r", linewidths=0.5)
        ax[i].axis("off")
    fig.suptitle(title)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def register(src, out, qc_png):
    name = os.path.basename(src)
    if os.path.exists(out):
        return f"{name}: exists"
    template = ants.image_read(TEMPLATE)
    pet = ants.image_read(str(src))
    if pet.dimension == 4:  # multi-frame: average the frames
        pet = ants.from_numpy(pet.numpy().mean(axis=-1), origin=pet.origin[:3], spacing=pet.spacing[:3],
                              direction=pet.direction[:3, :3])
    # antspyx 0.6.2 and later ignore random_seed
    reg = ants.registration(fixed=template, moving=pet, type_of_transform="SyN",
                            random_seed=SEED, verbose=False)
    warped = reg["warpedmovout"]
    ants.image_write(warped, str(out))
    qc_figure(warped, template, qc_png, name.replace(".nii.gz", ""))
    return f"{name}: done"


if __name__ == "__main__":
    cohort = sys.argv[1]
    out_dir, qc_dir = f"{DATA}/warped/{cohort}", f"{DATA}/qc/{cohort}"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(qc_dir, exist_ok=True)
    names = [os.path.basename(f) for f in sorted(glob.glob(f"{DATA}/nifti/{cohort}/*.nii.gz"))]
    with ProcessPoolExecutor(N_JOBS) as ex:
        for msg in ex.map(register, [f"{DATA}/nifti/{cohort}/{n}" for n in names], [f"{out_dir}/{n}" for n in names],
                          [f"{qc_dir}/{n.replace('.nii.gz', '.png')}" for n in names]):
            print(msg)
