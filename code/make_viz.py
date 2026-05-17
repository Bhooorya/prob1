"""Create the prediction-vs-GT visualizations and metrics plots."""
import os, cv2, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pickle

IMG_DIR = "/sessions/eloquent-busy-johnson/mnt/prob1/images-20260513T181525Z-3-001/images"
OUT = "/sessions/eloquent-busy-johnson/mnt/outputs"
ANN = "/sessions/eloquent-busy-johnson/mnt/prob1/annotations.csv"
df = pd.read_csv(ANN)

with open(f"{OUT}/pipeline_full.pkl", "rb") as f:
    data = pickle.load(f)
recs = pd.DataFrame(data["all_records"])
gt_recs = pd.DataFrame(data["all_gt_records"])
summary = data["summary"]

# 1. Side-by-side: GT vs prediction overlay on 12 images
np.random.seed(11)
img_names = sorted(df.image.unique())
sample = np.random.choice(img_names, 12, replace=False)

fig, axes = plt.subplots(3, 4, figsize=(18, 12))
for ax, name in zip(axes.flat, sample):
    img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, name)), cv2.COLOR_BGR2RGB)
    ax.imshow(img)
    sub_gt = df[df.image == name]
    for _, r in sub_gt.iterrows():
        a = np.deg2rad(r.angle_deg)
        ax.plot(r.center_x, r.center_y, 'rx', ms=10, mew=2, alpha=0.8)
        ax.plot([r.center_x, r.center_x+22*np.cos(a)], [r.center_y, r.center_y-22*np.sin(a)],
                '-r', lw=2, alpha=0.7)
    sub_pr = recs[recs.image == name]
    for _, r in sub_pr.iterrows():
        a = np.deg2rad(r.pred_angle)
        ax.plot(r.cx, r.cy, 'yo', ms=6, mfc='none', mec='yellow', mew=2)
        ax.plot([r.cx, r.cx+22*np.cos(a)], [r.cy, r.cy-22*np.sin(a)], '-y', lw=2, alpha=0.7)
    n_match = (sub_pr.matched_gt.notna()).sum() if len(sub_pr) else 0
    ax.set_title(f"{name[:8]} GT={len(sub_gt)} pred={len(sub_pr)} ok={n_match}", fontsize=9)
    ax.axis("off")
fig.suptitle("GT (red) vs Predictions (yellow)  -- arrow = joint->tab direction", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUT}/viz_predictions.png", dpi=110, bbox_inches="tight")
print("saved viz_predictions.png")

# 2. Metric distributions plot
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
center_errs = recs.dropna(subset=["center_err"]).center_err.values
angle_errs = recs.dropna(subset=["angle_err"]).angle_err.values
axes[0].hist(center_errs, bins=30, color="steelblue", edgecolor="white")
axes[0].set_title(f"Center distance (px)  mean={center_errs.mean():.2f}, median={np.median(center_errs):.2f}")
axes[0].set_xlabel("Distance (px)"); axes[0].set_ylabel("Count")
axes[1].hist(angle_errs, bins=36, range=(0,180), color="orangered", edgecolor="white")
axes[1].set_title(f"Angle error (°)  mean={angle_errs.mean():.2f}, median={np.median(angle_errs):.2f}")
axes[1].set_xlabel("|err| (°)"); axes[1].set_ylabel("Count")
# Per-fold F1 bar
folds = summary["folds"]
fs = [f["fold"] for f in folds]
f1s = [f["F1"] for f in folds]
ps = [f["P"] for f in folds]
rs = [f["R"] for f in folds]
x = np.arange(len(fs))
w = 0.25
axes[2].bar(x-w, ps, width=w, label="P", color="green")
axes[2].bar(x,   rs, width=w, label="R", color="blue")
axes[2].bar(x+w, f1s, width=w, label="F1", color="orange")
axes[2].set_xticks(x); axes[2].set_xticklabels([f"f{f}" for f in fs])
axes[2].set_ylim(0.85, 1.01)
axes[2].set_title("Per-fold P / R / F1")
axes[2].legend(loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/viz_metrics.png", dpi=110, bbox_inches="tight")
print("saved viz_metrics.png")

# 3. Confusion-style angle scatter
fig, ax = plt.subplots(figsize=(7, 6))
mr = recs.dropna(subset=["pred_angle", "gt_angle"])
ax.scatter(mr.gt_angle, mr.pred_angle, c=mr.angle_err, cmap="viridis_r", s=18, alpha=0.7)
ax.plot([0, 360], [0, 360], 'r--', lw=1, label="y=x")
ax.plot([0, 180], [180, 360], 'r:', lw=1, alpha=0.6, label="180° flip")
ax.plot([180, 360], [0, 180], 'r:', lw=1, alpha=0.6)
ax.set_xlabel("GT angle (°)"); ax.set_ylabel("Predicted angle (°)")
ax.set_title("Predicted vs GT angle (color = err)")
ax.set_xlim(0,360); ax.set_ylim(0,360); ax.legend()
fig.colorbar(ax.collections[0], ax=ax, label="|err| (°)")
fig.tight_layout()
fig.savefig(f"{OUT}/viz_angle_scatter.png", dpi=110, bbox_inches="tight")
print("saved viz_angle_scatter.png")

# 4. Failure-case viz: show some FNs and angle-flips
# Pick 3 FN cases and 3 large-angle-err cases
fns = gt_recs[gt_recs.matched == False].head(3)
flips = recs.dropna(subset=["angle_err"]).query("angle_err > 120").head(3)
cases = []
for _, r in fns.iterrows(): cases.append(("FN", r.image, r.gx, r.gy, r.gt_angle, None, None))
for _, r in flips.iterrows(): cases.append(("FLIP", r.image, r.cx, r.cy, r.gt_angle, r.pred_angle, r.angle_err))
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, c in zip(axes.flat, cases):
    kind, img_name, x, y, ga, pa, ae = c
    img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, img_name)), cv2.COLOR_BGR2RGB)
    pad = 60
    h, w = img.shape[:2]
    x1, y1 = max(0, int(x)-pad), max(0, int(y)-pad)
    x2, y2 = min(w, int(x)+pad), min(h, int(y)+pad)
    crop = img[y1:y2, x1:x2]
    ax.imshow(crop)
    ax.plot(x-x1, y-y1, 'rx', ms=14, mew=2)
    a = np.deg2rad(ga); ax.plot([x-x1, x-x1+30*np.cos(a)], [y-y1, y-y1-30*np.sin(a)], '-r', lw=2)
    if pa is not None:
        ap = np.deg2rad(pa); ax.plot([x-x1, x-x1+30*np.cos(ap)], [y-y1, y-y1-30*np.sin(ap)], '-y', lw=2)
        ax.set_title(f"{kind}: GT={ga:.0f}° pred={pa:.0f}° err={ae:.0f}°", fontsize=9)
    else:
        ax.set_title(f"{kind}: GT={ga:.0f}° (no detection)", fontsize=9)
    ax.axis("off")
fig.suptitle("Failure cases (FN = missed lid; FLIP = 180° angle error)", fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUT}/viz_failures.png", dpi=110, bbox_inches="tight")
print("saved viz_failures.png")
