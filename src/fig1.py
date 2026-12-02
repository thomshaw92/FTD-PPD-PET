"""Figure 1: the frontotemporal composite and reference regions in a sporadic bvFTD and a PPD patient."""
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from common import DATA, DERIVED, LABELS, OUT, style
from regions import masks

style()
# the patient whose ft/whole brain value is closest to their group median
d = pd.read_csv(f"{DERIVED}/clinical.csv").merge(pd.read_csv(f"{DERIVED}/metrics_patients.csv"), on="pid")
cases = {}
for g in ("Sporadic bvFTD", "PPD"):
    v = d.loc[d.group == g].set_index("pid").ft_wholebrain.dropna()
    cases[g] = ((v - v.median()).abs().idxmin(), v)
scans = {g: nib.as_closest_canonical(nib.load(f"{DATA}/warped/patients/{pid}.nii.gz")) for g, (pid, _) in cases.items()}
ref = scans["Sporadic bvFTD"]
assert all(s.shape == ref.shape and np.allclose(s.affine, ref.affine) for s in scans.values()), "scans not on one grid"

parcels, ft, cereb, refs = masks(ref)
brain = refs["whole_brain"]
# later regions are drawn over earlier ones (the pons lies within the brainstem)
REGIONS = {"Frontotemporal composite": ("#7cc8f0", ft),
           "Cerebellum": ("#1a3c9e", np.any([parcels[n] for n in cereb], axis=0)),
           "Brainstem": ("#2ca02c", refs["brainstem"]),
           "Pons": ("#f27cc0", refs["pons"]),
           "FTLD reference cluster": ("#7b2fa8", refs["ftld_ref_cluster"])}
overlay = np.zeros(ref.shape + (4,))
for colour, m in REGIONS.values():
    overlay[m] = (*to_rgb(colour), 0.65)

# in each plane, the slice showing the most regions, then the most region voxels
stack = np.stack([m for _, m in REGIONS.values()])
cut = []
for axis in range(3):
    n = stack.sum(axis=tuple(a + 1 for a in range(3) if a != axis))
    cut.append(int(np.lexsort((n.sum(0), (n > 0).sum(0)))[-1]))
mm = nib.affines.apply_affine(ref.affine, cut)
print(f"Fig1: {', '.join(f'{g} {pid}' for g, (pid, _) in cases.items())}; "
      f"slices x = {mm[0]:.0f}, y = {mm[1]:.0f}, z = {mm[2]:.0f} mm")

zoom = ref.header.get_zooms()[:3]
VIEWS = (("Axial", 2, 0, 1, "R", "L"), ("Coronal", 1, 0, 2, "R", "L"), ("Sagittal", 0, 1, 2, "A", "P"))
fig = plt.figure(figsize=(7.5, 5.4))
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.12], width_ratios=[1, 1, 1, 0.05], hspace=0.3, wspace=0.05)
for row, (g, (pid, v)) in enumerate(cases.items()):
    img = np.asanyarray(scans[g].dataobj).astype(float)
    img /= img[brain].mean()
    for col, (view, axis, h, vert, right, left) in enumerate(VIEWS):
        ax = fig.add_subplot(gs[row, col])
        idx = tuple(cut[axis] if a == axis else slice(None) for a in range(3))
        kw = dict(origin="lower", aspect=zoom[vert] / zoom[h], interpolation="nearest")
        im = ax.imshow(img[idx].T, cmap="gray", vmin=0, vmax=1.6, **kw)
        ax.imshow(overlay[idx].transpose(1, 0, 2), **kw)
        ax.text(0.98, 0.5, right, color="w", ha="right", va="center", transform=ax.transAxes)
        ax.text(0.02, 0.5, left, color="w", ha="left", va="center", transform=ax.transAxes)
        ax.set_title(f"({chr(97 + row * 3 + col)}) {view.lower()}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        if col == 0:
            ax.set_ylabel(f"{g}\n{LABELS['ft_wholebrain']} {v[pid]:.3f}\n(group median {v.median():.3f})")
fig.colorbar(im, cax=fig.add_subplot(gs[:2, 3]), label="Uptake / whole-brain mean")
leg = fig.add_subplot(gs[2, :])
leg.axis("off")
leg.legend(handles=[Patch(color=c, label=r) for r, (c, _) in REGIONS.items()], loc="center", ncol=3, frameon=False)
fig.savefig(f"{OUT}/Fig1.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT}/Fig1.pdf", bbox_inches="tight")
