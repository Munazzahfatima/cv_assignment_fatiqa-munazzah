"""
Dense SIFT + Bag of Visual Words + Linear SVM
Dataset : pizza / steak / sushi  (train + test merged, 300 images)
Protocol: RepeatedStratifiedKFold (5 folds x N repeats), visual vocabulary is
          learned INSIDE each training fold (no leakage from the held-out fold).

Usage:
    python src/dense_sift_bow.py --data_dir ../../data --out_dir results \
        --words 10 50 100 200 400 --repeats 10
"""
import argparse, glob, json, os, time
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)

SEED = 42


# ----------------------------------------------------------------------------
# 1. Data: merge original train/ and test/ folders into a single pool
# ----------------------------------------------------------------------------
def load_paths(data_dir):
    paths, labels = [], []
    classes = sorted(d for d in os.listdir(os.path.join(data_dir, "train"))
                     if os.path.isdir(os.path.join(data_dir, "train", d)))
    for split in ("train", "test"):
        for ci, c in enumerate(classes):
            for p in sorted(glob.glob(os.path.join(data_dir, split, c, "*"))):
                if p.lower().endswith((".jpg", ".jpeg", ".png")):
                    paths.append(p); labels.append(ci)
    return paths, np.array(labels), classes


# ----------------------------------------------------------------------------
# 2. Dense SIFT: SIFT descriptors on a regular grid, two scales
# ----------------------------------------------------------------------------
def dense_sift(path, max_side=256, step=12, sizes=(16, 32)):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    s = max_side / max(h, w)
    img = cv2.resize(img, (int(round(w * s)), int(round(h * s))))
    h, w = img.shape
    kps = [cv2.KeyPoint(float(x), float(y), sz)
           for sz in sizes
           for y in range(sz // 2, h - sz // 2, step)
           for x in range(sz // 2, w - sz // 2, step)]
    _, d = cv2.SIFT_create().compute(img, kps)
    return d.astype(np.float32)


def extract_all(paths, cache):
    if os.path.exists(cache):
        z = np.load(cache)
        return z["desc"], z["img_idx"]
    descs, idx = [], []
    for i, p in enumerate(paths):
        d = dense_sift(p)
        descs.append(d); idx.append(np.full(len(d), i, dtype=np.int32))
    desc, img_idx = np.concatenate(descs), np.concatenate(idx)
    np.savez_compressed(cache, desc=desc, img_idx=img_idx)
    return desc, img_idx


# ----------------------------------------------------------------------------
# 3. Bag of visual words
# ----------------------------------------------------------------------------
def build_vocab(desc, img_idx, train_imgs, k, max_desc=60000, seed=SEED):
    mask = np.isin(img_idx, train_imgs)
    X = desc[mask]
    rng = np.random.RandomState(seed)
    if len(X) > max_desc:
        X = X[rng.choice(len(X), max_desc, replace=False)]
    return MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=2048,
                           n_init=3, max_iter=100).fit(X)


def histograms(km, desc, img_idx, n_imgs):
    words = km.predict(desc)
    k = km.n_clusters
    H = np.bincount(img_idx.astype(np.int64) * k + words,
                    minlength=n_imgs * k).reshape(n_imgs, k).astype(np.float64)
    H /= H.sum(1, keepdims=True)          # L1 normalise (descriptor counts differ)
    return np.sqrt(H)                      # Hellinger / power normalisation


# ----------------------------------------------------------------------------
# 4. Experiment for one vocabulary size
# ----------------------------------------------------------------------------
def run_k(k, desc, img_idx, y, n_classes, repeats, C):
    n = len(y)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    rows = []
    cm = np.zeros((n_classes, n_classes))
    score_sum = np.zeros((n, n_classes)); score_cnt = np.zeros(n)
    for f, (tr, te) in enumerate(rskf.split(np.zeros(n), y)):
        km = build_vocab(desc, img_idx, tr, k)
        H = histograms(km, desc, img_idx, n)
        clf = LinearSVC(C=C, max_iter=20000, random_state=SEED).fit(H[tr], y[tr])
        pred = clf.predict(H[te])
        p, r, f1, _ = precision_recall_fscore_support(
            y[te], pred, average="macro", zero_division=0)
        rows.append(dict(K=k, fold=f, repeat=f // 5, accuracy=accuracy_score(y[te], pred),
                         precision=p, recall=r, f1=f1))
        cm += confusion_matrix(y[te], pred, labels=range(n_classes))
        score_sum[te] += clf.decision_function(H[te]); score_cnt[te] += 1
    return pd.DataFrame(rows), cm, score_sum / score_cnt[:, None]


# ----------------------------------------------------------------------------
# 5. Plots
# ----------------------------------------------------------------------------
def plot_cm(cm, classes, k, repeats, path):
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{norm[i, j]*100:.1f}%\n({cm[i, j]/repeats:.1f})", ha="center",
                    va="center", color="white" if norm[i, j] > .5 else "black", fontsize=9)
    ax.set_xticks(range(len(classes)), classes); ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix, K={k}\n(% of row; avg count per repeat)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_top(paths, y, scores, classes, c, k, path, n=10):
    """Rows 1-2: top-n positives. Rows 3-4: hard negatives. Rows 5-6: easy negatives."""
    s = scores[:, c]
    order = np.argsort(-s)                                     # highest score first
    pos = [i for i in order if y[i] == c][:n]                  # true class c, highest score
    hard = [i for i in order if y[i] != c][:n]                 # other class, scored MOST like c
    easy = [i for i in order[::-1] if y[i] != c][:n]           # other class, scored LEAST like c
    blocks = ((pos, "POS", "green"), (hard, "HARD NEG", "red"), (easy, "EASY NEG", "tab:blue"))
    fig, axs = plt.subplots(6, 5, figsize=(13, 17))
    for b, (ids, tag, col) in enumerate(blocks):
        for j, i in enumerate(ids):
            ax = axs[b * 2 + j // 5, j % 5]
            ax.imshow(cv2.cvtColor(cv2.imread(paths[i]), cv2.COLOR_BGR2RGB))
            ax.set_title(f"{tag} score={s[i]:.2f}" + ("" if tag == "POS" else f"\ntrue: {classes[y[i]]}"),
                         fontsize=9, color=col)
    for ax in axs.ravel():
        ax.axis("off")
    fig.suptitle(f"Class '{classes[c]}', K={k}\n"
                 f"rows 1-2: top-{n} positives | rows 3-4: hard negatives (wrong class, highest score) | "
                 f"rows 5-6: easy negatives (wrong class, lowest score)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(path, dpi=75); plt.close(fig)


def plot_summary(summ, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in ("accuracy", "precision", "recall", "f1"):
        ax.errorbar(summ.index, summ[(m, "mean")], yerr=summ[(m, "std")], marker="o",
                    capsize=3, label=m)
    ax.set_xscale("log"); ax.set_xticks(summ.index, summ.index)
    ax.set_xlabel("Number of visual words (K)"); ax.set_ylabel("score (mean ± std)")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    # default: the shared dataset folder <root>/data (same one Assignment 2 uses)
    ap.add_argument("--data_dir", default=os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--words", type=int, nargs="+", default=[10, 50, 100, 200, 400])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--C", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    paths, y, classes = load_paths(a.data_dir)
    print(f"{len(paths)} images, classes={classes}, counts={np.bincount(y)}")
    t = time.time()
    desc, img_idx = extract_all(paths, os.path.join(a.out_dir, "dense_sift_cache.npz"))
    print(f"dense SIFT: {desc.shape} descriptors ({time.time()-t:.1f}s)")

    all_df = []
    for k in a.words:
        t = time.time()
        df, cm, scores = run_k(k, desc, img_idx, y, len(classes), a.repeats, a.C)
        all_df.append(df)
        plot_cm(cm, classes, k, a.repeats, os.path.join(a.out_dir, f"confusion_K{k}.png"))
        for c, name in enumerate(classes):
            plot_top(paths, y, scores, classes, c, k,
                     os.path.join(a.out_dir, f"top10_K{k}_{name}.png"))
        np.save(os.path.join(a.out_dir, f"confusion_K{k}.npy"), cm)
        print(f"K={k:4d}  acc={df.accuracy.mean():.3f}±{df.accuracy.std():.3f}  "
              f"F1={df.f1.mean():.3f}  ({time.time()-t:.0f}s)", flush=True)

    res = pd.concat(all_df)
    res.to_csv(os.path.join(a.out_dir, "fold_metrics.csv"), index=False, encoding="utf-8")
    summ = res.groupby("K")[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"])
    fmt = pd.DataFrame({m: summ[(m, "mean")].map("{:.3f}".format) + " ± " + summ[(m, "std")].map("{:.3f}".format)
                        for m in ("accuracy", "precision", "recall", "f1")})
    fmt.columns = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
    fmt.to_csv(os.path.join(a.out_dir, "summary.csv"), encoding="utf-8")
    with open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(fmt.to_markdown())
    plot_summary(summ, os.path.join(a.out_dir, "metrics_vs_K.png"))
    print(fmt.to_markdown())


if __name__ == "__main__":
    main()
