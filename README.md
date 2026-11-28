# Food Image Classification: Dense SIFT BoW vs. Pre-trained CNN Encodings (+ Linear SVM)

This repository holds two image-classification assignments on the **pizza / steak / sushi** dataset
(300 images, 3 classes). Both use a **Linear SVM**. They differ only in the image representation:

| | Assignment 1 | Assignment 2 |
|---|---|---|
| Features | Dense SIFT -> k-means **Bag of Visual Words** | Frozen **pre-trained CNN** embeddings (Hugging Face `timm`, ImageNet-1K / 21K) |
| Settings evaluated | K = 10, 50, 100, 200, 400 visual words | 5 models: ResNet-50, DenseNet-121, ConvNeXt-T (1K), EfficientNetV2-S, BiT-R50x1 (21K) |
| Best result (accuracy) | **61.2 ± 5.8 %** (K = 400) | **97.9 ± 1.6 %** (`tf_efficientnetv2_s.in21k`) |
| Code and full report | [`assignment 1/proj/`](assignment%201/proj/README.md) | [`assignment 2/`](assignment%202/README.md) |

## Common protocol (identical for both)

- **Data:** the provided `train/` and `test/` splits are **merged** into one pool of 300 images (pizza 103, steak 94, sushi 103).
- **Validation:** `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)` gives 50 folds. Both assignments use the same folds, so their numbers are directly comparable.
- **Metrics:** mean ± std over the 50 folds of Accuracy and macro-averaged Precision, Recall and F1.
- **Confusion matrix:** built from out-of-fold predictions and averaged over the 10 repeats.
- **Top-10 images per class:** ranked by the out-of-fold SVM score. Each figure shows:
  - **positives:** the class's own images with the highest score;
  - **hard negatives:** other classes' images with the highest score;
  - **easy negatives:** other classes' images with the lowest score.
- **Leakage control:** everything is fitted on the training fold only. That covers the k-means vocabulary, the feature scaler and the SVM.

## Setup

```bash
git clone <this-repo-url> && cd <repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r "assignment 2/requirements.txt" --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r "assignment 1/proj/requirements.txt"     # same shared versions + OpenCV
```

Then put the dataset in one shared folder at the top level. Both assignments read it:

```
data/train/{pizza,steak,sushi}/*.jpg
data/test/{pizza,steak,sushi}/*.jpg
```

(for example `unzip pizza_steak_sushi.zip -d data`). The dataset is not committed (see `.gitignore`).

## Run

```bash
# Assignment 1 (about 10 min on CPU)
cd "assignment 1/proj" && python src/dense_sift_bow.py --data_dir ../../data --out_dir results

# Assignment 2 (about 10 min on the first run, mostly weight downloads; about 1 min after that)
cd "assignment 2" && python build_notebook.py && jupyter nbconvert --to notebook --execute --inplace assignment2.ipynb
```

All library versions are pinned and shared across both assignments (Python 3.12, CPU only).

## Layout

```
assignment 1/proj/
  src/dense_sift_bow.py      # Dense SIFT + BoW + Linear SVM pipeline
  results/                   # summary, per-fold metrics, confusion matrices, top-10 figures
  README.md                  # method, results, usage
assignment 2/
  build_notebook.py          # pipeline source; writes assignment2.ipynb
  assignment2.ipynb          # executed notebook
  outputs/                   # summary, per-fold metrics, figures
  README.md                  # method, results, usage
```
