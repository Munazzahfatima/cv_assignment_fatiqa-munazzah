# Pre-trained CNN Encodings + Linear SVM (pizza / steak / sushi)

This project classifies 3 food classes using **frozen pre-trained CNNs as feature extractors**:
**pre-trained CNN (Hugging Face `timm`) -> global-pooled image embedding -> StandardScaler -> Linear SVM**.

Five models are evaluated: three pre-trained on ImageNet-1K and two on ImageNet-21K. Each one is
tested with **RepeatedStratifiedKFold (5 folds x 10 repeats = 50 evaluations per model)**.

## Method

| Step | Details |
|---|---|
| Data | The provided `train/` and `test/` folders are **merged** into one pool of 300 images (pizza 103, steak 94, sushi 103). |
| Encoders | Pre-trained weights from Hugging Face via `timm` (see the table below). Every model name contains `in1k` or `in21k`, so it is pre-trained on ImageNet-1K or ImageNet-21K. The classification head is removed (`num_classes=0`), so each image becomes its global-average-pooled embedding. Each model uses its own preprocessing (`timm.data.resolve_model_data_config`): resize, centre crop and normalisation. The weights are **frozen** (no fine-tuning). |
| Classifier | `StandardScaler` -> `sklearn.svm.LinearSVC` (C = 1, one-vs-rest, no hyper-parameter tuning). The scaler is fitted on the training fold only. |
| Validation | `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)`. |
| Metrics | Accuracy and **macro-averaged** precision, recall and F1 for each fold. We report the mean ± std over the 50 folds. |

| # | Hugging Face model | Architecture | Pre-training | Embedding dim |
|---|---|---|---|---|
| 1 | [`timm/resnet50.a1_in1k`](https://huggingface.co/timm/resnet50.a1_in1k) | ResNet-50 | ImageNet-1K | 2048 |
| 2 | [`timm/densenet121.tv_in1k`](https://huggingface.co/timm/densenet121.tv_in1k) | DenseNet-121 | ImageNet-1K | 1024 |
| 3 | [`timm/convnext_tiny.fb_in1k`](https://huggingface.co/timm/convnext_tiny.fb_in1k) | ConvNeXt-Tiny | ImageNet-1K | 768 |
| 4 | [`timm/tf_efficientnetv2_s.in21k`](https://huggingface.co/timm/tf_efficientnetv2_s.in21k) | EfficientNetV2-S | ImageNet-21K | 1280 |
| 5 | [`timm/resnetv2_50x1_bit.goog_in21k`](https://huggingface.co/timm/resnetv2_50x1_bit.goog_in21k) | BiT ResNetV2-50x1 | ImageNet-21K | 2048 |

## Results (mean ± std over 50 folds)

| Model | Pre-train | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| `tf_efficientnetv2_s.in21k` | IN-21K | **0.979 ± 0.016** | **0.980 ± 0.016** | **0.980 ± 0.016** | **0.980 ± 0.016** |
| `resnetv2_50x1_bit.goog_in21k` | IN-21K | 0.977 ± 0.020 | 0.978 ± 0.019 | 0.977 ± 0.020 | 0.977 ± 0.020 |
| `convnext_tiny.fb_in1k` | IN-1K | 0.954 ± 0.029 | 0.957 ± 0.026 | 0.954 ± 0.028 | 0.954 ± 0.028 |
| `resnet50.a1_in1k` | IN-1K | 0.949 ± 0.025 | 0.952 ± 0.023 | 0.949 ± 0.025 | 0.949 ± 0.025 |
| `densenet121.tv_in1k` | IN-1K | 0.933 ± 0.027 | 0.937 ± 0.026 | 0.934 ± 0.027 | 0.933 ± 0.027 |

![metrics comparison](outputs/figures/metrics_comparison.png)

Raw numbers are in two files:
- [`outputs/per_fold_metrics.csv`](outputs/per_fold_metrics.csv): every fold.
- [`outputs/summary_mean_std.csv`](outputs/summary_mean_std.csv): the table above, with 4 decimals.

**Observations**
- **ImageNet-21K beats ImageNet-1K.** The two 21K encoders reach about 98% accuracy. That is 2.5 to 4.5 points above the three 1K encoders, and their fold-to-fold std is also smaller (0.016-0.020 vs 0.025-0.029). ImageNet-21K contains many more fine-grained food categories, so its features transfer better to this task.
- **The two 21K models and the 1K models are close among themselves.** Within each group the differences are smaller than one std. EfficientNetV2-S and BiT are practically tied, and ConvNeXt-T and ResNet-50 are too. DenseNet-121 is the weakest.
- **Compared with Assignment 1:** Dense SIFT + Bag of Words reaches at best 61.2% accuracy, with K=400 visual words (same data, same 50 folds, same seed). Learned CNN features are about 35 points better, even without any fine-tuning.

## Confusion matrices

These are built from out-of-fold predictions: every image is predicted once per repeat by a model
that never saw it. Left panels show the count averaged over the 10 repeats (each matrix sums to 300).
Right panels are row-normalised (recall per class).

![confusion matrices](outputs/figures/confusion_matrices.png)

For the best model (EfficientNetV2-S, 21K), per-class recall is pizza 96.1%, steak 99.9% and sushi 98.0%.
The main remaining error is pizza predicted as sushi. For the 1K models, sushi -> steak and pizza -> sushi are the most common errors.

## Top-10 positives and negatives per class

For every model and every class there is one figure, `outputs/figures/top10_<model>_<class>.png`
(5 x 3 = 15 figures, 3 rows x 10 images each). Images are ranked by the SVM decision score for that class.
The score is **out-of-fold** (each image is scored only by models that never saw it) and averaged over
the 10 repeats. "Negatives" are shown in **both** common senses, the same as in Assignment 1:

| Row | Group | Meaning |
|---|---|---|
| 1 (green) | **Positives** | The 10 images *of that class* with the **highest** score: the most confident correct detections. |
| 2 (red) | **Hard negatives** | The 10 images *of other classes* with the **highest** score for that class: the most confusing ones. |
| 3 (blue) | **Easy negatives** | The 10 images *of other classes* with the **lowest** score for that class: the ones rejected most confidently. |

Each title shows `true -> predicted` and the score. A red frame means the image is misclassified overall.

Example: class pizza, best model:

![](outputs/figures/top10_tf_efficientnetv2_s.in21k_pizza.png)

## Usage

```bash
git clone <your-repo-url> && cd <your-repo>
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu   # pinned, Python 3.12

# the dataset lives in ONE shared folder at the top level, used by both assignments:
#   <root>/data/train/{pizza,steak,sushi}, <root>/data/test/{pizza,steak,sushi}
# (from <root>:  unzip pizza_steak_sushi.zip -d data)
# the notebook reads ../data by default; override with the DATA_DIR environment variable

python build_notebook.py                      # (re)generates assignment2.ipynb from the source in this script
jupyter nbconvert --to notebook --execute --inplace assignment2.ipynb   # or open it and "Run All"
```

- The pre-trained weights (about 1 GB in total) are downloaded from Hugging Face on the first run.
- Embeddings are cached in `outputs/features/*.npy`, which is git-ignored.
- On a CPU, the first run takes about 10 minutes, mostly for downloads and feature extraction. Later runs take about 1 minute.
- To try other models, edit the `MODELS` list in `build_notebook.py`. Any `timm` model name works.

## Reproducibility
- Seed 42 is used for the CV splits and the SVM, and the library versions are pinned in `requirements.txt`. Feature extraction is deterministic, because the models run in eval mode with no augmentation.
- Re-running with the pinned versions gave an identical `summary_mean_std.csv`.
- All result text files are written as UTF-8.

## Repository layout

```
build_notebook.py       # source of the whole pipeline; writes assignment2.ipynb
assignment2.ipynb       # executed notebook with all outputs
outputs/
  summary_mean_std.csv  # results table
  per_fold_metrics.csv  # all 50 folds x 5 models
  figures/              # metrics_comparison.png, confusion_matrices.png, top10_<model>_<class>.png
requirements.txt
```

## Notes / limitations
- C was fixed at 1. Tuning it, or adding more data augmentation, was not explored.
- The 50 folds overlap (the same images appear in many training sets), so the std describes fold-to-fold spread, not a confidence interval on the true accuracy.
- Only the 300 provided images were used. With this little data, frozen features plus a linear classifier is a sensible choice; fine-tuning would risk overfitting.
