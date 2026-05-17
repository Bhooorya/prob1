"""Final end-to-end pipeline with best settings, run 5-fold CV, save detailed results."""
import os, cv2, numpy as np, pandas as pd, json, pickle
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

IMG_DIR = "/sessions/eloquent-busy-johnson/mnt/prob1/images-20260513T181525Z-3-001/images"
df = pd.read_csv("/sessions/eloquent-busy-johnson/mnt/prob1/annotations.csv")
OUT = "/sessions/eloquent-busy-johnson/mnt/outputs"

# Detectors
def make_blob(min_area, max_area, min_circ, min_inertia, min_dist=18):
    p = cv2.SimpleBlobDetector_Params()
    p.filterByColor = False
    p.filterByArea = True; p.minArea = min_area; p.maxArea = max_area
    p.filterByCircularity = True; p.minCircularity = min_circ
    p.filterByConvexity = False
    p.filterByInertia = True; p.minInertiaRatio = min_inertia
    p.minDistBetweenBlobs = min_dist
    return cv2.SimpleBlobDetector_create(p)

DETECTORS = [
    make_blob(200, 3500, 0.45, 0.20),
    make_blob(200, 3500, 0.35, 0.15),
    make_blob(150, 3500, 0.5, 0.3),
    make_blob(120, 3500, 0.3, 0.1, min_dist=14),
]

def detect_blobs(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    reps = [
        cv2.createCLAHE(clipLimit=2, tileGridSize=(8,8)).apply(gray),
        hsv[..., 2],
        cv2.createCLAHE(clipLimit=3, tileGridSize=(4,4)).apply(gray),
        255 - gray,
        cv2.GaussianBlur(gray, (5,5), 0),
    ]
    all_kps = []
    for rep in reps:
        for d in DETECTORS:
            kps = d.detect(rep)
            for k in kps: all_kps.append((k.pt[0], k.pt[1], k.size))
    all_kps = sorted(all_kps, key=lambda t: -t[2])
    final = []
    for k in all_kps:
        ok = True
        for f in final:
            if (f[0]-k[0])**2 + (f[1]-k[1])**2 < 12**2: ok=False; break
        if ok: final.append(k)
    return final

def extract_features(img_bgr, cx, cy):
    H, W = img_bgr.shape[:2]
    cx_i, cy_i = int(round(cx)), int(round(cy))
    pad = 32
    x1, y1 = max(0, cx_i-pad), max(0, cy_i-pad)
    x2, y2 = min(W, cx_i+pad), min(H, cy_i+pad)
    if x2-x1 < 50 or y2-y1 < 50: return None
    crop_bgr = img_bgr[y1:y2, x1:x2]
    crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    s, v, h_ch = crop_hsv[..., 1], crop_hsv[..., 2], crop_hsv[..., 0]
    yy, xx = np.mgrid[:crop_bgr.shape[0], :crop_bgr.shape[1]]
    rr = np.hypot(yy - (cy_i-y1), xx - (cx_i-x1))
    inner = rr < 9
    middle = (rr >= 9) & (rr < 18)
    outer = (rr >= 22) & (rr < 30)
    feats = []
    for region in [inner, middle, outer]:
        if region.sum() == 0: feats.extend([0]*6); continue
        feats += [v[region].mean(), v[region].std(), s[region].mean(), s[region].std(),
                  h_ch[region].mean(), h_ch[region].std()]
    feats += [v[inner].mean() - v[outer].mean() if (inner.sum() and outer.sum()) else 0,
              v[middle].mean() - v[outer].mean() if (middle.sum() and outer.sum()) else 0,
              s[inner].mean() - s[outer].mean() if (inner.sum() and outer.sum()) else 0,
              v[outer].mean() if outer.sum() else 0,
              s[middle].mean() if middle.sum() else 0]
    g1 = cv2.Sobel(v.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    g2 = cv2.Sobel(v.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(g1**2 + g2**2)
    feats += [mag.mean(), mag.std(), mag.max(),
              mag[middle].mean() if middle.sum() else 0]
    return np.array(feats, dtype=np.float32)

# Angle
N_THETA = 360
R_MIN, R_MAX = 4, 28
N_R = R_MAX - R_MIN
TOP_ROWS = list(range(8, 18))  # rows 8..17 -- best from sweep

def get_polar_bgr(img_bgr, cx, cy):
    H, W = img_bgr.shape[:2]
    thetas = np.deg2rad(np.arange(N_THETA))
    out = np.zeros((N_R, N_THETA, 3), dtype=np.float32)
    for ri, r in enumerate(range(R_MIN, R_MAX)):
        rr = r + 0.5
        xs = cx + rr * np.cos(thetas)
        ys = cy - rr * np.sin(thetas)
        x0 = np.floor(xs).astype(int); y0 = np.floor(ys).astype(int)
        dx = xs - x0; dy = ys - y0
        valid = (x0 >= 0) & (x0+1 < W) & (y0 >= 0) & (y0+1 < H)
        idx = np.where(valid)[0]
        if len(idx) == 0: continue
        for c in range(3):
            v00 = img_bgr[y0[idx], x0[idx], c].astype(np.float32)
            v01 = img_bgr[y0[idx], x0[idx]+1, c].astype(np.float32)
            v10 = img_bgr[y0[idx]+1, x0[idx], c].astype(np.float32)
            v11 = img_bgr[y0[idx]+1, x0[idx]+1, c].astype(np.float32)
            out[ri, idx, c] = (1-dx[idx])*(1-dy[idx])*v00 + dx[idx]*(1-dy[idx])*v01 + \
                              (1-dx[idx])*dy[idx]*v10 + dx[idx]*dy[idx]*v11
    mu = out.mean(axis=1, keepdims=True); sd = out.std(axis=1, keepdims=True)+1e-6
    return (out - mu)/sd

def aligned(polar, angle_deg):
    return np.roll(polar, int(round(-angle_deg)) % N_THETA, axis=1)

def predict_angle(polar, tmpl_top):
    sub = polar[TOP_ROWS]
    F_p = np.fft.fft(sub, axis=1)
    F_t = np.fft.fft(tmpl_top, axis=1)
    corr = np.real(np.fft.ifft(F_p * np.conj(F_t), axis=1)).sum(axis=(0,2))
    return int(np.argmax(corr)) % 360

# ---- main ----
img_names = sorted(df.image.unique())
img_cache = {n: cv2.imread(os.path.join(IMG_DIR, n)) for n in img_names}
print("Detecting blob candidates...")
all_cands = []
for n in img_names:
    img = img_cache[n]
    sub = df[df.image == n]
    gts = np.array(list(zip(sub.center_x, sub.center_y))) if len(sub) else np.zeros((0,2))
    blobs = detect_blobs(img)
    for cx, cy, sz in blobs:
        feat = extract_features(img, cx, cy)
        if feat is None: continue
        if len(gts):
            d = np.hypot(gts[:,0]-cx, gts[:,1]-cy)
            label = 1 if d.min() < 15 else 0
        else: label = 0
        all_cands.append((n, cx, cy, sz, label, feat))
print(f"Candidates: {len(all_cands)} ({sum(c[4] for c in all_cands)} pos)")

print("Precomputing GT polars...")
gt_polar = {}
for _, r in df.iterrows():
    gt_polar[(r.image, r.center_x, r.center_y)] = (get_polar_bgr(img_cache[r.image], r.center_x, r.center_y), r.angle_deg)

# 5-fold CV
kf = KFold(n_splits=5, shuffle=True, random_state=42)
folds = list(kf.split(img_names))
fold_results = []
all_records = []  # one per detected lid (matched or not)
all_gt_records = []  # one per GT lid for FN tracking

for fold, (tr_i, te_i) in enumerate(folds):
    train_imgs = set(img_names[i] for i in tr_i)
    test_imgs = set(img_names[i] for i in te_i)
    # Train RF
    train_cands = [c for c in all_cands if c[0] in train_imgs]
    Xtr = np.stack([c[5] for c in train_cands])
    ytr = np.array([c[4] for c in train_cands])
    rf = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=0,
                                 n_jobs=-1, class_weight="balanced_subsample")
    rf.fit(Xtr, ytr)
    # Template
    train_polars = [aligned(pol, ang) for (im, _, _), (pol, ang) in gt_polar.items() if im in train_imgs]
    tmpl = np.median(np.stack(train_polars, axis=0), axis=0)
    tmpl_top = tmpl[TOP_ROWS]
    # Evaluate
    tp=fp=fn=0; dists=[]; angle_errs=[]
    for n in test_imgs:
        sub = df[df.image == n]
        gts = list(zip(sub.center_x, sub.center_y, sub.angle_deg))
        img_cands = [c for c in all_cands if c[0]==n]
        if not img_cands:
            fn += len(gts)
            for gx, gy, ga in gts:
                all_gt_records.append({"fold": fold, "image": n, "gx": gx, "gy": gy, "gt_angle": ga, "matched": False})
            continue
        X = np.stack([c[5] for c in img_cands])
        scores = rf.predict_proba(X)[:,1]
        keep_idx = np.where(scores > 0.5)[0]
        kept = [(img_cands[i][1], img_cands[i][2], scores[i]) for i in keep_idx]
        kept = sorted(kept, key=lambda t: -t[2])
        nms = []
        for k in kept:
            ok = True
            for f_ in nms:
                if (f_[0]-k[0])**2 + (f_[1]-k[1])**2 < 22**2: ok=False; break
            if ok: nms.append(k)
        # angle predictions
        det_records = []
        for cxk, cyk, sc in nms:
            pol = get_polar_bgr(img_cache[n], cxk, cyk)
            pa = predict_angle(pol, tmpl_top)
            det_records.append({"fold": fold, "image": n, "cx": cxk, "cy": cyk, "score": sc,
                                "pred_angle": pa, "matched_gt": None, "gt_angle": None,
                                "center_err": None, "angle_err": None})
        if not nms or not gts:
            fp += len(nms); fn += len(gts)
            all_records.extend(det_records)
            for gx, gy, ga in gts:
                all_gt_records.append({"fold": fold, "image": n, "gx": gx, "gy": gy, "gt_angle": ga, "matched": False})
            continue
        cost = np.full((len(nms), len(gts)), 1e6)
        for i, (cxk, cyk, _) in enumerate(nms):
            for j, (gx, gy, _) in enumerate(gts):
                v = np.hypot(cxk-gx, cyk-gy)
                if v <= 25: cost[i,j] = v
        ri, ci = linear_sum_assignment(cost)
        used_d = set(); used_g = set()
        for i, j in zip(ri, ci):
            if cost[i,j] < 1e6:
                tp += 1; dists.append(cost[i,j])
                pa = det_records[i]["pred_angle"]
                gx, gy, ga = gts[j]
                ae = abs(((pa - ga + 180) % 360) - 180)
                angle_errs.append(ae)
                det_records[i].update({"matched_gt": j, "gt_angle": ga, "center_err": cost[i,j], "angle_err": ae})
                used_d.add(i); used_g.add(j)
        fp += len(nms) - len(used_d)
        fn += len(gts) - len(used_g)
        all_records.extend(det_records)
        for j, (gx, gy, ga) in enumerate(gts):
            all_gt_records.append({"fold": fold, "image": n, "gx": gx, "gy": gy, "gt_angle": ga,
                                    "matched": j in used_g})
    P = tp/(tp+fp) if tp+fp else 0
    R = tp/(tp+fn) if tp+fn else 0
    F1 = 2*P*R/(P+R) if P+R else 0
    ae = np.array(angle_errs)
    fold_results.append({"fold": fold, "TP": tp, "FP": fp, "FN": fn, "P": P, "R": R, "F1": F1,
                         "center_dist_mean": float(np.mean(dists)) if dists else None,
                         "center_dist_median": float(np.median(dists)) if dists else None,
                         "angle_err_mean": float(ae.mean()) if len(ae) else None,
                         "angle_err_median": float(np.median(ae)) if len(ae) else None,
                         "angle_within_5": float((ae<5).mean()) if len(ae) else None,
                         "angle_within_10": float((ae<10).mean()) if len(ae) else None,
                         "angle_within_30": float((ae<30).mean()) if len(ae) else None})
    print(f"Fold{fold}: TP={tp} FP={fp} FN={fn} P={P:.4f} R={R:.4f} F1={F1:.4f}  cdist={np.mean(dists):.2f}px  angle mean={ae.mean():.2f}° med={np.median(ae):.2f}°")

# Overall
TP = sum(f["TP"] for f in fold_results)
FP = sum(f["FP"] for f in fold_results)
FN = sum(f["FN"] for f in fold_results)
P = TP/(TP+FP) if TP+FP else 0
R = TP/(TP+FN) if TP+FN else 0
F1 = 2*P*R/(P+R) if P+R else 0
matched = [r for r in all_records if r["matched_gt"] is not None]
all_errs = np.array([r["angle_err"] for r in matched])
all_dists = np.array([r["center_err"] for r in matched])
print(f"\n=== OVERALL (5-fold CV) ===")
print(f"TP={TP} FP={FP} FN={FN}")
print(f"Precision={P:.4f}  Recall={R:.4f}  F1={F1:.4f}")
print(f"Center distance (matched): mean={all_dists.mean():.2f}px median={np.median(all_dists):.2f}px")
print(f"Angle error (matched):     mean={all_errs.mean():.2f}°  median={np.median(all_errs):.2f}°")
print(f"  within 5°: {(all_errs<5).mean()*100:.1f}%  within 10°: {(all_errs<10).mean()*100:.1f}%")
print(f"  within 30°: {(all_errs<30).mean()*100:.1f}%  flip (>150°): {(all_errs>150).mean()*100:.1f}%")

summary = {
    "folds": fold_results,
    "overall": {
        "TP": TP, "FP": FP, "FN": FN,
        "precision": P, "recall": R, "f1": F1,
        "center_dist_mean_px": float(all_dists.mean()),
        "center_dist_median_px": float(np.median(all_dists)),
        "angle_mean_abs_deg": float(all_errs.mean()),
        "angle_median_abs_deg": float(np.median(all_errs)),
        "angle_p25_deg": float(np.percentile(all_errs, 25)),
        "angle_p75_deg": float(np.percentile(all_errs, 75)),
        "angle_within_5_deg_pct": float((all_errs<5).mean()*100),
        "angle_within_10_deg_pct": float((all_errs<10).mean()*100),
        "angle_within_30_deg_pct": float((all_errs<30).mean()*100),
        "angle_flip_pct": float((all_errs>150).mean()*100),
    }
}
with open(f"{OUT}/pipeline_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
records_df = pd.DataFrame(all_records)
records_df.to_csv(f"{OUT}/detection_records.csv", index=False)
gt_df = pd.DataFrame(all_gt_records)
gt_df.to_csv(f"{OUT}/gt_records.csv", index=False)
with open(f"{OUT}/pipeline_full.pkl", "wb") as f:
    pickle.dump({"summary": summary, "all_records": all_records, "all_gt_records": all_gt_records}, f)
print("\nSaved pipeline_summary.json, detection_records.csv, gt_records.csv, pipeline_full.pkl")
