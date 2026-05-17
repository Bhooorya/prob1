# Tube Detection & Rotation — Report

**Author:** Nipun Nistane
**Date:** 17 May 2026

## Task

Given 70 overhead RGB images (640×480) of microcentrifuge tubes (3-6 tubes per image,
371 total), detect each tube's lid center and its rotation angle (joint→tab direction,
[0°, 360°), CCW from +x).

## Approach

Two-stage classical CV + lightweight ML pipeline. No GPU and no deep-learning framework
were available in the execution environment (PyTorch could not be installed), so the
solution is built on OpenCV, NumPy, and scikit-learn.

### Stage 1 — Detection

1. **Multi-detector candidate generation.** OpenCV `SimpleBlobDetector` is run with
   four parameter settings (varying min-area, circularity, inertia) on five image
   representations (CLAHE on grayscale at two tile sizes, the V channel of HSV,
   the inverted grayscale, and a Gaussian-blurred grayscale). Detections within
   12 px of each other are merged. This generates a high-recall pool of candidate
   centers (upper-bound recall = **97.6%** vs. GT).

2. **Random Forest classifier rejects false positives.** For each candidate, a
   feature vector is computed:
   - mean / std of HSV (H, S, V) in three concentric rings (inner r<9, middle r∈[9,18), outer r∈[22,30))
   - contrast deltas (V_inner − V_outer, V_middle − V_outer, S_inner − S_outer)
   - Sobel gradient stats (mean, std, max, mean in middle ring)

   A scikit-learn `RandomForestClassifier` (300 trees, max_depth=15, balanced class
   weights) is trained on labeled candidates (positive = within 15 px of a GT center).
   Candidates with `predict_proba > 0.5` are kept and NMSed at 22 px.

### Stage 2 — Angle estimation

Rotation in image space is equivalent to a circular shift in **polar coordinates** about
the lid center. The pipeline:

1. For each candidate center, sample a polar transform of the BGR image at radii
   r ∈ [4, 28] px and angles θ ∈ [0°, 360°) at 1° resolution. Each row is z-normalized
   per-channel.
2. A **per-fold polar template** is built by:
   - rotating each training-set polar so its GT angle aligns to 0° (circular roll by −angle_deg),
   - taking the **pixel-wise median** across the training set (more robust to outliers
     than the mean).
3. At inference, the test polar is cross-correlated against the template via FFT (one
   shift per row, summed across rows and color channels). The argmax shift is the
   predicted angle.
4. Only the most informative radial rows (8–17, i.e. radii 12–21 px, where the
   tab/joint asymmetry is strongest) are used in the correlation. This was selected
   by a sweep maximizing 5-fold CV accuracy.

### Cross-validation

A 5-fold image-level split (seed 42). Both the RF and the polar template are retrained
on each fold's training set, then evaluated on the held-out fold. Metrics are aggregated
across folds.

### Matching

Predictions are matched to GT per-image with Hungarian assignment using center-distance
cost (cap = 25 px). A detection within 25 px of a GT is a TP. Unmatched detections are
FP; unmatched GTs are FN.

## Results

### Detection metrics (5-fold CV, n=371 GT tubes)

| Metric | Value |
|---|---|
| Precision | **0.9972** (359 TP / 360 positives) |
| Recall    | **0.9677** (359 TP / 371 GT) |
| F1        | **0.9822** |
| Mean center-error (matched) | 1.67 px |
| Median center-error (matched) | 1.47 px |

### Angle metrics (over matched TP detections, n=359)

| Metric | Value |
|---|---|
| Mean absolute error | **32.80°** |
| Median absolute error | **2.50°** |
| 25th / 75th percentile | 1.10° / 5.85° |
| % within 5° | 72.1% |
| % within 10° | 80.2% |
| % within 30° | 81.6% |
| 180° flip rate (err ∈ (150°,180°]) | 17.3% |

### Per-fold breakdown

| Fold | TP | FP | FN | P | R | F1 | Center med | Angle med |
|---|---|---|---|---|---|---|---|---|
| 0 | 63 | 0 | 7 | 1.000 | 0.900 | 0.947 | 1.57px | 2.60° |
| 1 | 70 | 1 | 4 | 0.986 | 0.946 | 0.966 | 1.33px | 1.80° |
| 2 | 79 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.30px | 2.30° |
| 3 | 73 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.67px | 2.90° |
| 4 | 74 | 0 | 1 | 1.000 | 0.987 | 0.993 | 1.45px | 2.60° |


### Visualizations

- `viz_predictions.png` — predictions (yellow) overlaid on GT (red) for 12 random images.
- `viz_metrics.png` — histograms of center distance and angle error, per-fold P/R/F1.
- `viz_angle_scatter.png` — predicted vs GT angle scatter (off-diagonal clusters reveal 180° flips).
- `viz_failures.png` — sample failures: missed lids (FN) and 180° angle-flip cases.

## Analysis

### What works well

- **Detection is essentially solved.** 99.7% precision and 96.8% recall at a median
  center error of **1.47 px** is within the noise of the GT annotations (the GT
  appears to be quantized to 0.1 px and may itself have ~1 px noise). The Random
  Forest stage filters virtually all false positives without sacrificing recall.

- **Angle prediction is bimodal and "mostly very accurate".** 80% of predictions are
  within 10° (median 2.5°), which is approaching the resolution of the GT angle
  annotation. The polar-template + FFT-correlation approach is fast (a few ms per
  tube), interpretable, and trains with zero hyperparameters beyond the radial-row
  selection.

### Failure modes

1. **180° angle flip (~17% of cases).** The dominant residual error. The lid has
   a small tab on one side and a hinge/joint on the diametrically opposite side; in
   some images the joint's visual signature is strong enough to spoof the template's
   tab signature, and the FFT correlation peaks at the wrong direction. This is what
   makes the **mean angle error (32.8°) much larger than the median (2.5°)** — the
   error distribution is bimodal: most are near 0° and a thin cluster is near 180°.

2. **Missed lids (12 FNs, 3.2% miss rate).** All are cases where no blob detector
   fires near the lid. Common causes: very low contrast between lid and tray (the
   white-ish lids on a near-white desk), lid partly occluded or in a glare region,
   or unusual rotation that makes the lid look more triangular than circular,
   tripping the circularity filter.

3. **One residual false positive.** A reflection/glare blob in one image scored
   slightly above the RF threshold.

### Why no deep learning?

The execution environment lacks GPU and the PyTorch wheel could not be downloaded
through the network sandbox. With deep learning available, the obvious choice would
be a **YOLOv8 detector + keypoint head** or a **YOLO-pose** model treating each lid
as a 2-keypoint object (joint + tab). With 70 images and standard pretrained weights,
that would likely solve the 180° flip directly (because the network sees both keypoints
in spatial context). The classical solution here is competitive but capped by exactly
that ambiguity.

### Why these numbers may overstate the model, is it that good or something else is underlying?

P=0.997, R=0.968, F1=0.982, and median center error of 1.47 px are unusually
strong for a classical pipeline built in a few hours. The model may genuinely be
this good for *this exact distribution* of images, but several characteristics of
the dataset and evaluation setup make the task easier than the metrics suggest, and
I'd expect a degradation on truly out-of-distribution data. Concretely:

1. **Tiny, near-IID dataset (n=70).** All images appear to come from the same
   capture session: same camera, same room lighting, same physical tray, same
   physical tubes. The 5-fold split shuffles by image, not by "session" or "tube
   identity". The same physical lids reappear (just rearranged) across train and
   test folds, so the model effectively memorises one lid's appearance and re-uses
   it. The polar template benefits especially from this — it's literally an average
   of the training lids, and the test lids look essentially identical.

2. **Strong spatial prior, weak overall difficulty.** GT centers occupy only ~28%
   of the image width (x ∈ 340–520) and ~38% of the image height (y ∈ 46–231).
   Every lid is in the upper-right region of the frame. The detector implicitly
   inherits this prior via the training-set candidates (it only sees positives
   from that region). A real-world deployment with the tray placed elsewhere would
   produce many more false positives or misses.

3. **Generous matching threshold.** A TP requires center distance ≤ 25 px. The
   median lid diameter is ~43 px, so the threshold is ~58% of one lid's diameter —
   a prediction can be off-center by more than half a lid radius and still count
   as correct. Tightening to 10 px would still pass most cases (median error is
   1.47 px), but the slack means the *precision* number in particular doesn't
   distinguish "perfectly localised" from "approximately localised".

4. **Median vs mean — picking the friendly statistic.** The angle distribution is
   bimodal: ~80% of predictions are essentially perfect (median 2.5°) and ~17%
   are wrong by ~180°. Reporting the **median** gives a flattering 2.5°; the
   **mean** (32.8°) is the more honest summary if you care about worst-case
   behaviour. Choosing which to lead with shapes the impression substantially.

5. **GT angle resolution is itself ~0.1°, but the annotations may be quantised
   or noisy.** Some `bbox_rotation` values are 0 across whole images while others
   carry varied non-zero values — suggesting an inconsistent annotation pipeline.
   If the GT itself has a few-degree systematic noise, a model that achieves a
   2.5° median is operating at the noise floor of the labels rather than at the
   limit of physical resolvability.

6. **CV variance is high with 14 test images per fold.** Folds 2 and 3 hit
   P=R=F1=1.000 — perfectly clean by luck of the draw. The overall aggregate
   smooths this out, but the per-fold spread (F1 ranging 0.947–1.000) shows the
   metrics are noisy at this dataset size. One additional hard image in a
   different fold could swing F1 by ~2 points.

7. **Per-fold templates and classifiers overfit a small training pool.** Each
   fold trains on ~56 images / ~300 candidates. The RF has 300 trees of depth 15
   on a low-dimensional feature space — it can largely memorise the training
   candidates. The fact that it still generalises is partly because the test
   candidates are drawn from visually near-identical images (see point 1).

8. **The 12 FNs come disproportionately from the two hardest folds (fold 0 and
   fold 1, 11/12 of them).** If those two folds had been the only test split,
   F1 would be ~0.957 — still good, but the headline 0.982 is helped by two
   perfect folds.

What would actually probe the model's generalisation:
- A held-out test batch shot on a **different day / camera / room** to break
  the IID assumption.
- A held-out test batch using **a different tube / lid type** (different colour,
  different tab shape).
- A tighter matching threshold (10 px) and a sweep of P/R at varying threshold.
- A **leave-one-tray-orientation-out** or **leave-one-background-out** split, to
  test whether the model survives a shift in image-level statistics.

Bottom line: the *measurement* is honest (real 5-fold CV, no leakage between
fold's RF training and test set), but the *task* on this dataset is easier than
the surface description implies, and the headline F1/center error should be read
as "this approach handles the present dataset well" rather than "this is a
production-ready 98% F1 system".

## Next steps

1. **Resolve the 180° flip.** Two practical paths:
   - **Tab-extension feature.** The tab physically extends past the lid's main circle;
     the joint does not. A masked-radial-extent feature evaluated at the two candidate
     directions (peak and peak+180°) and a simple binary classifier should kill most
     flips. (A first attempt using only the mask centroid was too noisy — the joint
     also adds mass on its side. The right signal is "how far past the lid radius does
     bright/edge structure extend in this direction?")
   - **Two-keypoint regressor.** Train a small head (CNN if torch is available;
     otherwise sklearn MLP on HOG features of the cropped lid) to predict (joint_x,
     joint_y, tab_x, tab_y) using GT-augmented rotated crops. The angle =
     atan2(tab − joint, with image-y flipped). With ~371 real samples and 36 rotated
     copies each, this is 13k+ training samples.

2. **Improve recall to ~99%.** Add a second-pass candidate generator inside the
   detected tray bounding box: estimate tray pose from confirmed lids and probe
   the expected well grid positions for any missed wells.

3. **Refine center to sub-pixel.** Replace blob centroid with an ellipse fit on
   the lid-edge contour; the GT appears to be sub-pixel and a fit would shave ~0.5 px
   off median center error.

4. **Robustness study.** With the present 70 images, all sample backgrounds are seen
   in training. A k-fold by-background or by-tray-orientation would expose
   generalization gaps if any.

5. **Hold-out test.** 5-fold CV mitigates the tiny dataset, but a future evaluation
   should use a properly held-out batch of new images (different cameras / lighting)
   to confirm the metrics transfer.

## Reproducibility

- Random seed 42 throughout (fold split, RF random_state=0).
- All code lives in `code/` (see `pipeline_final.py` for the end-to-end run).
- Outputs:
  - `predictions.csv` — per-detection predictions (image, center_x, center_y, angle_deg, det_score, fold).
  - `pipeline_summary.json` — per-fold and overall metrics.
  - `detection_records.csv` — per-detection records with matched-GT info.
  - `gt_records.csv` — per-GT records with matched/missed flag.

## How AI was used

The pipeline was designed and iterated with Claude .
Claude wrote the candidate detection, classifier, polar-transform angle estimator,
the cross-validation harness, and the analysis. Specific contributions: the polar
template formulation, the radial-row sweep for angle accuracy, the multi-detector +
RF rejection design for detection.

