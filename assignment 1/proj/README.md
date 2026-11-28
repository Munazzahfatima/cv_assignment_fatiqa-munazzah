# Dense SIFT + Bag of Visual Words + Linear SVM (pizza / steak / sushi)

Image classification of 3 food classes using a classical pipeline:
**dense SIFT -> k-means visual vocabulary -> histogram of visual words -> Linear SVM**,
evaluated for vocabulary sizes **K = 10, 50, 100, 200, 400** with
**RepeatedStratifiedKFold (5 folds x 10 repeats = 50 evaluations per K)**.

## Method

| Step | Details |
|---|---|
| Data | The provided `train/` and `test/` folders are **merged** into one pool of 300 images (pizza 103, steak 94, sushi 103). |
| Dense SIFT | Grayscale, resized so the longest side is 256 px. SIFT (OpenCV) computed on a regular grid, step 12 px, two patch sizes (16 and 32 px). About 660 128-d descriptors per image. |
| Vocabulary | `MiniBatchKMeans` with K clusters, fitted on up to 60k random descriptors **from the training folds only**. The vocabulary is rebuilt inside every CV fold, so the held-out images never influence it. |
| Image representation | Histogram of visual-word assignments over all descriptors, L1-normalised, then square-rooted (Hellinger / power normalisation). |
| Classifier | `sklearn.svm.LinearSVC` (C = 1, one-vs-rest, no hyper-parameter tuning). |
| Validation | `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)`. |
| Metrics | Accuracy and **macro-averaged** precision, recall, F1 per fold. We report mean ± std over the 50 folds. |

## Results (mean ± std over 50 folds)

|   K | Accuracy      | Precision (macro)   | Recall (macro)   | F1 (macro)    |
|----:|:--------------|:--------------------|:-----------------|:--------------|
|  10 | 0.450 ± 0.069 | 0.448 ± 0.071       | 0.449 ± 0.070    | 0.440 ± 0.071 |
|  50 | 0.576 ± 0.063 | 0.579 ± 0.069       | 0.578 ± 0.063    | 0.570 ± 0.065 |
| 100 | 0.597 ± 0.061 | 0.602 ± 0.064       | 0.599 ± 0.062    | 0.595 ± 0.061 |
| 200 | 0.602 ± 0.063 | 0.606 ± 0.068       | 0.604 ± 0.063    | 0.599 ± 0.064 |
| 400 | **0.612 ± 0.058** | **0.618 ± 0.063** | **0.613 ± 0.057** | **0.610 ± 0.058** |

![metrics vs K](results/metrics_vs_K.png)

Raw per-fold numbers: [`results/fold_metrics.csv`](results/fold_metrics.csv).

**Observations**
- Going from K=10 to K=50 is the big jump (45.0% -> 57.6% accuracy). Gains then flatten:
  K=100 reaches 59.7%, K=200 60.2%, and K=400 is best (61.2%).
- The std across folds is about 0.06 (each fold tests only 60 images). That is larger than the
  gaps between K = 100, 200 and 400 (at most 1.5 points), so those three are **not clearly
  distinguishable** on this 300-image dataset. Only K=10 is clearly worse.
- Chance level is about 33%. Dense SIFT + BoW is a weak, purely local-gradient
  representation (no colour), so roughly 60% is a reasonable ceiling for this method.

## Confusion matrices

Computed by summing predictions over all 50 held-out folds (each image is predicted 10 times,
once per repeat). Cells show the row-normalised percentage and, in brackets, the average
count per repeat (the whole matrix sums to 300).

| K=10 | K=50 | K=100 | K=200 | K=400 |
|---|---|---|---|---|
| ![](results/confusion_K10.png) | ![](results/confusion_K50.png) | ![](results/confusion_K100.png) | ![](results/confusion_K200.png) | ![](results/confusion_K400.png) |

At K=400 (best) the per-class recall is pizza 68.3%, steak 66.3%, sushi 49.4%. Sushi is the hardest
class and is confused with both pizza and steak.

## Top-10 positives and negatives per class

For every K and every class there is one figure `results/top10_K{K}_{class}.png`
(15 figures in total, 6 rows x 5 images). Ranking uses the SVM decision score of that class,
**out-of-fold** (each image is scored only by models that never saw it; scores are averaged
over the 10 repeats). "Negatives" are shown in **both** common senses:

| Rows | Group | Meaning |
|---|---|---|
| 1-2 (green) | **Positives** | The 10 images *of that class* with the highest score: the most confident correct detections. |
| 3-4 (red) | **Hard negatives** | The 10 images *of other classes* with the **highest** score for that class: the most confident false positives, i.e. what the model finds most confusing. |
| 5-6 (blue) | **Easy negatives** | The 10 images *of other classes* with the **lowest** score for that class: the ones the model rejects most confidently. |

The true label is printed on every negative.

Example, class steak at K=200:

![](results/top10_K200_steak.png)

## Usage

```bash
git clone <your-repo-url> && cd <your-repo>
pip install -r requirements.txt        # exact versions are pinned (tested on Python 3.12)

# the dataset lives in ONE shared folder at the top level, used by both assignments:
#   <root>/data/train/{pizza,steak,sushi}, <root>/data/test/{pizza,steak,sushi}
# (from <root>:  unzip pizza_steak_sushi.zip -d data)

python src/dense_sift_bow.py --data_dir ../../data --out_dir results \
       --words 10 50 100 200 400 --repeats 10
```

Options: `--words` vocabulary sizes, `--repeats` CV repeats, `--C` SVM regularisation.
The full experiment takes about 8-10 minutes on one CPU core (about 75 s of that is the
one-off dense SIFT extraction, which is cached in `results/dense_sift_cache.npz`, git-ignored).

## Reproducibility
- Seed 42 everywhere, and library versions are pinned in `requirements.txt`. These are the
  **same versions as Assignment 2** (numpy, pandas, scikit-learn, matplotlib), so both
  assignments run in one environment. The reported numbers come from a full run (dense SIFT
  extraction included) with exactly these versions; see `results/run_log.txt`.
  Different library versions (especially scikit-learn / OpenCV) can change the numbers slightly.
- All result text files (`summary.csv`, `summary.md`, `fold_metrics.csv`) are written as UTF-8,
  so the "±" sign displays correctly on Windows and on GitHub.

## Repository layout

```
src/dense_sift_bow.py   # whole pipeline: features, BoW, CV, metrics, plots
results/                # summary.csv/md, fold_metrics.csv, confusion_K*.png, top10_K*_*.png, metrics_vs_K.png, run_log.txt
requirements.txt
```

## Notes / limitations
- C was fixed at 1 and the dense-SIFT grid (step, patch sizes) was not tuned.
- The 50 folds overlap (the same images appear in many training sets), so the std describes
  fold-to-fold spread, not a confidence interval on the true accuracy.
