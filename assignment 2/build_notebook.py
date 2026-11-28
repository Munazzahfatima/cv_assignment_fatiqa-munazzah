"""Builds assignment2.ipynb (run once; then execute the notebook)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Assignment 2 — Image Classification with Pre-trained CNN Encodings + Linear SVM

**Dataset:** Pizza / Steak / Sushi (300 images, 3 classes). The provided train/test split is merged back into one pool.

**Pipeline:** frozen pre-trained CNN (Hugging Face `timm` weights, ImageNet-1K or ImageNet-21K) → global-pooled embedding → `StandardScaler` → `LinearSVC`.

**Evaluation:** `RepeatedStratifiedKFold` (5 folds × 10 repeats = 50 fits per model). We report mean ± std of macro Precision, Recall, F1 and Accuracy, the confusion matrix, and the 10 most confident positive / negative images per class.

| # | Hugging Face model | Pre-training | Embedding dim |
|---|---|---|---|
| 1 | `timm/resnet50.a1_in1k` | ImageNet-1K | 2048 |
| 2 | `timm/densenet121.tv_in1k` | ImageNet-1K | 1024 |
| 3 | `timm/convnext_tiny.fb_in1k` | ImageNet-1K | 768 |
| 4 | `timm/tf_efficientnetv2_s.in21k` | ImageNet-21K | 1280 |
| 5 | `timm/resnetv2_50x1_bit.goog_in21k` | ImageNet-21K | 2048 |
""")

code(r"""
import os, glob, time
import numpy as np, pandas as pd
import torch, timm
import matplotlib.pyplot as plt, seaborn as sns
from PIL import Image
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
torch.set_num_threads(os.cpu_count())
SEED, N_SPLITS, N_REPEATS = 42, 5, 10
DATA_DIR = os.environ.get("DATA_DIR", "../data")   # shared dataset folder (train/ + test/), same one Assignment 1 uses
OUT_DIR = "outputs"
FEAT_DIR, FIG_DIR = f"{OUT_DIR}/features", f"{OUT_DIR}/figures"
os.makedirs(FEAT_DIR, exist_ok=True); os.makedirs(FIG_DIR, exist_ok=True)

MODELS = [
    "resnet50.a1_in1k",
    "densenet121.tv_in1k",
    "convnext_tiny.fb_in1k",
    "tf_efficientnetv2_s.in21k",
    "resnetv2_50x1_bit.goog_in21k",
]
""")

md("## 1. Load and merge the train + test images")
code(r"""
CLASSES = sorted(os.listdir(f"{DATA_DIR}/train"))
paths, labels = [], []
for split in ["train", "test"]:
    for ci, c in enumerate(CLASSES):
        for p in sorted(glob.glob(f"{DATA_DIR}/{split}/{c}/*.jpg")):
            paths.append(p); labels.append(ci)
paths, y = np.array(paths), np.array(labels)
print("Classes:", CLASSES)
print("Total images:", len(y), "| per class:", dict(zip(CLASSES, np.bincount(y))))
""")

md("## 2. Extract frozen CNN embeddings (classifier head removed, `num_classes=0` → global-pooled features)")
code(r"""
@torch.no_grad()
def extract_features(model_name, batch_size=32):
    cache = f"{FEAT_DIR}/{model_name}.npy"
    if os.path.exists(cache):
        return np.load(cache)
    model = timm.create_model(model_name, pretrained=True, num_classes=0).eval()
    cfg = timm.data.resolve_model_data_config(model)
    tf = timm.data.create_transform(**cfg, is_training=False)
    feats = []
    for i in range(0, len(paths), batch_size):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + batch_size]])
        feats.append(model(x).numpy())
    feats = np.concatenate(feats).astype(np.float32)
    np.save(cache, feats)
    return feats

FEATURES = {}
for m in MODELS:
    t = time.time()
    FEATURES[m] = extract_features(m)
    print(f"{m:35s} features {FEATURES[m].shape}  ({time.time() - t:.1f}s)")
""")

md("## 3. Linear SVM with Repeated Stratified 5-Fold Cross-Validation (5 folds × 10 repeats)")
code(r"""
def evaluate(X, y):
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    fold_rows = []
    oof_scores = np.zeros((N_REPEATS, len(y), len(CLASSES)))   # out-of-fold decision scores per repeat
    oof_pred = np.zeros((N_REPEATS, len(y)), dtype=int)
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        r = k // N_SPLITS
        clf = make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=20000, random_state=SEED))
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        oof_scores[r, te] = clf.decision_function(X[te])
        oof_pred[r, te] = pred
        p, rc, f1, _ = precision_recall_fscore_support(y[te], pred, average="macro", zero_division=0)
        fold_rows.append(dict(repeat=r, fold=k % N_SPLITS, precision=p, recall=rc, f1=f1,
                              accuracy=accuracy_score(y[te], pred)))
    return pd.DataFrame(fold_rows), oof_scores, oof_pred

RESULTS, SCORES, PREDS = {}, {}, {}
for m in MODELS:
    RESULTS[m], SCORES[m], PREDS[m] = evaluate(FEATURES[m], y)

METRICS = ["precision", "recall", "f1", "accuracy"]
summary = pd.DataFrame({
    m: {f"{k}": f"{RESULTS[m][k].mean():.4f} ± {RESULTS[m][k].std():.4f}" for k in METRICS}
    for m in MODELS}).T
summary.index.name = "model"
summary.columns = ["Precision (macro)", "Recall (macro)", "F1 (macro)", "Accuracy"]
summary.to_csv(f"{OUT_DIR}/summary_mean_std.csv")
pd.concat({m: RESULTS[m] for m in MODELS}).to_csv(f"{OUT_DIR}/per_fold_metrics.csv")
summary
""")

code(r"""
means = pd.DataFrame({m: RESULTS[m][METRICS].mean() for m in MODELS}).T
stds = pd.DataFrame({m: RESULTS[m][METRICS].std() for m in MODELS}).T
ax = means.plot.bar(yerr=stds, capsize=3, figsize=(11, 5), rot=15, width=0.8)
ax.set_ylim(0.6, 1.0); ax.set_ylabel("score (mean ± std over 50 folds)")
ax.set_title("Linear SVM on frozen CNN embeddings — Repeated Stratified 5-Fold CV")
ax.legend(loc="lower right", ncol=4); plt.tight_layout()
plt.savefig(f"{FIG_DIR}/metrics_comparison.png", dpi=150); plt.show()
""")

md("## 4. Confusion matrices\nOut-of-fold predictions; counts are averaged over the 10 repeats (each repeat predicts every image exactly once). Right panel: row-normalised (recall per class).")
code(r"""
fig, axes = plt.subplots(len(MODELS), 2, figsize=(10, 4.2 * len(MODELS)))
for i, m in enumerate(MODELS):
    cm = np.mean([confusion_matrix(y, PREDS[m][r], labels=range(len(CLASSES))) for r in range(N_REPEATS)], axis=0)
    cmn = cm / cm.sum(1, keepdims=True)
    sns.heatmap(cm, annot=True, fmt=".1f", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[i, 0], cbar=False)
    sns.heatmap(cmn, annot=True, fmt=".3f", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[i, 1], cbar=False, vmin=0, vmax=1)
    for a, t in zip(axes[i], ["counts (avg over repeats)", "row-normalised"]):
        a.set_xlabel("Predicted"); a.set_ylabel("True"); a.set_title(f"{m}\n{t}", fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/confusion_matrices.png", dpi=120); plt.show()
""")

md(r"""
## 5. Top-10 most confident positives and negatives per class

Confidence = the Linear SVM's one-vs-rest decision score for that class, taken from **out-of-fold** predictions (the image was never in the training fold) and averaged over the 10 repeats.

For every model and every class there is one figure `outputs/figures/top10_<model>_<class>.png` (5 models × 3 classes = 15 figures) with three rows of 10 images. "Negatives" are shown in **both** common senses (same layout as Assignment 1):

| Row | Group | Meaning |
|---|---|---|
| 1 (green) | **Positives** | the 10 images *of that class* with the **highest** score: most confident correct detections |
| 2 (red) | **Hard negatives** | the 10 images *of other classes* with the **highest** score for that class: most confident false alarms / most confusing |
| 3 (blue) | **Easy negatives** | the 10 images *of other classes* with the **lowest** score for that class: most confidently rejected |

Each title shows `true → predicted` and the score. A red frame means the image is misclassified overall.
To keep the notebook small, only the best model's figures are displayed below; all 15 are saved as PNGs.
""")
code(r"""
from IPython.display import Image as IPImage, display
GROUPS = [("POSITIVES", "green"), ("HARD NEG", "red"), ("EASY NEG", "tab:blue")]

def top10_groups(m, ci, n=10):
    s = SCORES[m].mean(0)[:, ci]
    order = np.argsort(-s)                                 # highest score first
    pos = [i for i in order if y[i] == ci][:n]
    hard = [i for i in order if y[i] != ci][:n]
    easy = [i for i in order[::-1] if y[i] != ci][:n]
    return [pos, hard, easy]

def plot_top10(m, ci):
    mean_scores = SCORES[m].mean(0); pred = mean_scores.argmax(1)
    fig, axes = plt.subplots(3, 10, figsize=(20, 7.4))
    for r, (idx, (tag, col)) in enumerate(zip(top10_groups(m, ci), GROUPS)):
        for j, k in enumerate(idx):
            ax = axes[r, j]
            ax.imshow(Image.open(paths[k]).convert("RGB").resize((160, 160))); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{CLASSES[y[k]]}→{CLASSES[pred[k]]}\nscore {mean_scores[k, ci]:+.2f}", fontsize=8, color=col)
            ok = pred[k] == y[k]
            for sp in ax.spines.values(): sp.set_edgecolor("green" if ok else "red"); sp.set_linewidth(2.5)
        axes[r, 0].set_ylabel(tag, fontsize=11, color=col, rotation=0, ha="right", va="center")
    fig.suptitle(f"{m} — class '{CLASSES[ci]}': top-10 positives | hard negatives | easy negatives", fontsize=14)
    plt.tight_layout()
    path = f"{FIG_DIR}/top10_{m}_{CLASSES[ci]}.png"
    plt.savefig(path, dpi=80); plt.close(fig)
    return path

best = max(MODELS, key=lambda m: RESULTS[m]["f1"].mean())
print("Best model by mean macro-F1:", best)
for m in MODELS:
    for ci in range(len(CLASSES)):
        p = plot_top10(m, ci)
        if m == best:
            display(IPImage(filename=p))
print("Saved", len(MODELS) * len(CLASSES), "figures to", FIG_DIR)
""")

md("## 6. Results summary")
code(r"""
ranked = means.sort_values("f1", ascending=False)
for m in ranked.index:
    r = RESULTS[m]
    print(f"{m:32s} Acc {r.accuracy.mean():.4f}±{r.accuracy.std():.4f} | P {r.precision.mean():.4f}±{r.precision.std():.4f} "
          f"| R {r.recall.mean():.4f}±{r.recall.std():.4f} | F1 {r.f1.mean():.4f}±{r.f1.std():.4f}")
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "assignment2.ipynb")
print("wrote assignment2.ipynb")
