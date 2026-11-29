# Assignment 2: Pre-trained CNN Features + Linear SVM

We classify food images into 3 classes: **pizza, steak, sushi**.

## Method

1. **Data:** We combine the given train and test folders into one set of 300 images (pizza 103, steak 94, sushi 103).
2. **CNN features:** We use 5 CNN models that were already trained on ImageNet. We download them from Hugging Face. We remove their last layer, so each model turns an image into a feature vector. The CNNs are **not** trained again.
3. **Classifier:** We scale the features and train a **Linear SVM** on them.

**Testing:** We use **Repeated Stratified 5-Fold** cross-validation, repeated 10 times (50 tests for each model, seed 42).

## Models Used

| # | Model (Hugging Face) | Trained on |
|---|---|---|
| 1 | [`timm/resnet50.a1_in1k`](https://huggingface.co/timm/resnet50.a1_in1k) | ImageNet-1K |
| 2 | [`timm/densenet121.tv_in1k`](https://huggingface.co/timm/densenet121.tv_in1k) | ImageNet-1K |
| 3 | [`timm/convnext_tiny.fb_in1k`](https://huggingface.co/timm/convnext_tiny.fb_in1k) | ImageNet-1K |
| 4 | [`timm/tf_efficientnetv2_s.in21k`](https://huggingface.co/timm/tf_efficientnetv2_s.in21k) | ImageNet-21K |
| 5 | [`timm/resnetv2_50x1_bit.goog_in21k`](https://huggingface.co/timm/resnetv2_50x1_bit.goog_in21k) | ImageNet-21K |

## Results (average ± std over 50 tests)

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| EfficientNetV2-S (21K) | **0.979 ± 0.016** | **0.980 ± 0.016** | **0.980 ± 0.016** | **0.980 ± 0.016** |
| BiT ResNetV2-50 (21K) | 0.977 ± 0.020 | 0.978 ± 0.019 | 0.977 ± 0.020 | 0.977 ± 0.020 |
| ConvNeXt-Tiny (1K) | 0.954 ± 0.029 | 0.957 ± 0.026 | 0.954 ± 0.028 | 0.954 ± 0.028 |
| ResNet-50 (1K) | 0.949 ± 0.025 | 0.952 ± 0.023 | 0.949 ± 0.025 | 0.949 ± 0.025 |
| DenseNet-121 (1K) | 0.933 ± 0.027 | 0.937 ± 0.026 | 0.934 ± 0.027 | 0.933 ± 0.027 |

![metrics comparison](outputs/figures/metrics_comparison.png)

**What we see:**
- All 5 models work very well (93% to 98% accuracy).
- The **ImageNet-21K models are the best** (about 98%). ImageNet-21K has many more classes, including more food, so its features fit this task better.
- The best model is **EfficientNetV2-S (21K), with 97.9% accuracy**.
- Assignment 1 (Dense SIFT) reached only 61.2%, so CNN features are much better.

## Confusion Matrix

The diagonal shows correct predictions. For the best model, the correct rates are pizza 96.1%, steak 99.9% and sushi 98.0%.

![confusion matrices](outputs/figures/confusion_matrices.png)

## Top 10 Positive and Negative Images

For every model and every class there is one figure: `outputs/figures/top10_<model>_<class>.png`.

- **Positives (green):** the 10 images of this class that the model is most sure about.
- **Hard negatives (red):** the 10 images from other classes that the model most wrongly thinks belong to this class.
- **Easy negatives (blue):** the 10 images from other classes that the model is most sure do *not* belong to this class.

Example: pizza, best model

![](outputs/figures/top10_tf_efficientnetv2_s.in21k_pizza.png)

## How to Run

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
jupyter nbconvert --to notebook --execute --inplace assignment2.ipynb
```

- Put the dataset in a `data` folder next to this folder: `data/train/{pizza,steak,sushi}` and `data/test/{pizza,steak,sushi}`.
- You can also open `assignment2.ipynb` and click **Run All**.
- The first run downloads the models (about 1 GB) and takes about 10 minutes on a CPU.

## Files

```
assignment2.ipynb   full code with all outputs
outputs/            tables and figures
requirements.txt    library versions
```
