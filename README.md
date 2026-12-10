# Image Classification: Dense SIFT vs Pre-trained CNN Features

We classify food images into 3 classes: **pizza, steak, sushi**.

| | Assignment 1 | Assignment 2 |
|---|---|---|
| Features | Dense SIFT + Bag of Visual Words | Pre-trained CNN encodings (ImageNet-1K / 21K) |
| Classifier | Linear SVM | Linear SVM |
| Settings tested | K = 10, 50, 100, 200, 400 visual words | 5 pre-trained models |
| Best accuracy | **61.2% ± 5.8** (K = 400) | **97.9% ± 1.6** (EfficientNetV2-S, 21K) |
| Details | [assignment 1/README.md](assignment%201/README.md) | [assignment 2/README.md](assignment%202/README.md) |

## Dataset and Evaluation

- The given train and test folders are combined into one set of **300 images** (pizza 103, steak 94, sushi 103).
- **Repeated Stratified 5-Fold** cross-validation, repeated 10 times (50 tests per setting, seed 42).
- We report the **mean ± std** of Precision, Recall, F1-score and Accuracy.
- For each setting we show the **confusion matrix** and, for each class, the **10 most confident positive images** and **10 negative images**.

## Assignment 1: Dense SIFT + Bag of Words + Linear SVM

SIFT features are taken on a regular grid. They are grouped into K visual words with k-means, and each image becomes a histogram of visual words. The visual words are learned only from the training images of each fold.

| K | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| 10 | 0.450 ± 0.069 | 0.448 ± 0.071 | 0.449 ± 0.070 | 0.440 ± 0.071 |
| 50 | 0.576 ± 0.063 | 0.579 ± 0.069 | 0.578 ± 0.063 | 0.570 ± 0.065 |
| 100 | 0.597 ± 0.061 | 0.602 ± 0.064 | 0.599 ± 0.062 | 0.595 ± 0.061 |
| 200 | 0.602 ± 0.063 | 0.606 ± 0.068 | 0.604 ± 0.063 | 0.599 ± 0.064 |
| 400 | **0.612 ± 0.058** | **0.618 ± 0.063** | **0.613 ± 0.057** | **0.610 ± 0.058** |

![metrics vs K](assignment%201/results/metrics_vs_K.png)

## Assignment 2: Pre-trained CNN Features + Linear SVM

Each frozen CNN (from Hugging Face, via `timm`) turns an image into a feature vector. The features are scaled and a Linear SVM is trained on them.

| Model | Trained on | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|---|
| `tf_efficientnetv2_s.in21k` | ImageNet-21K | **0.979 ± 0.016** | **0.980 ± 0.016** | **0.980 ± 0.016** | **0.980 ± 0.016** |
| `resnetv2_50x1_bit.goog_in21k` | ImageNet-21K | 0.977 ± 0.020 | 0.978 ± 0.019 | 0.977 ± 0.020 | 0.977 ± 0.020 |
| `convnext_tiny.fb_in1k` | ImageNet-1K | 0.954 ± 0.029 | 0.957 ± 0.026 | 0.954 ± 0.028 | 0.954 ± 0.028 |
| `resnet50.a1_in1k` | ImageNet-1K | 0.949 ± 0.025 | 0.952 ± 0.023 | 0.949 ± 0.025 | 0.949 ± 0.025 |
| `densenet121.tv_in1k` | ImageNet-1K | 0.933 ± 0.027 | 0.937 ± 0.026 | 0.934 ± 0.027 | 0.933 ± 0.027 |

![metrics comparison](assignment%202/outputs/figures/metrics_comparison.png)

## Conclusion

- Pre-trained CNN features are far better than Dense SIFT Bag of Words: about **98% vs 61%** accuracy.
- For Dense SIFT, more visual words help, but the gain is small after K = 100.
- ImageNet-21K models beat ImageNet-1K models, probably because ImageNet-21K covers many more classes, including more food.

## Repository Layout

```
assignment 1/   Dense SIFT + BoW: code, results, README
assignment 2/   Pre-trained CNNs: notebook, outputs, README
```
