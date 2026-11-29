# Assignment 1: Dense SIFT + Bag of Words + Linear SVM

We classify food images into 3 classes: **pizza, steak, sushi**.

## Method

1. **Data:** We combine the given train and test folders into one set of 300 images (pizza 103, steak 94, sushi 103).
2. **Dense SIFT:** We convert each image to grayscale and resize it (longest side 256 px). Then we take SIFT features on a regular grid: every 12 px, with patch sizes of 16 and 32 px. This gives about 660 features per image.
3. **Visual words:** We group the SIFT features into **K** groups with k-means. Each group is one "visual word". We test **K = 10, 50, 100, 200, 400**.
4. **Bag of Words:** We count how many times each visual word appears in an image. This count (a histogram) is the image's feature vector.
5. **Classifier:** We train a **Linear SVM** on these histograms.

**Testing:** We use **Repeated Stratified 5-Fold** cross-validation, repeated 10 times (50 tests for each K, seed 42). The visual words are learned only from the training images of each fold, so the test images are never seen during training.

## Results (average ± std over 50 tests)

| K | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| 10 | 0.450 ± 0.069 | 0.448 ± 0.071 | 0.449 ± 0.070 | 0.440 ± 0.071 |
| 50 | 0.576 ± 0.063 | 0.579 ± 0.069 | 0.578 ± 0.063 | 0.570 ± 0.065 |
| 100 | 0.597 ± 0.061 | 0.602 ± 0.064 | 0.599 ± 0.062 | 0.595 ± 0.061 |
| 200 | 0.602 ± 0.063 | 0.606 ± 0.068 | 0.604 ± 0.063 | 0.599 ± 0.064 |
| 400 | **0.612 ± 0.058** | **0.618 ± 0.063** | **0.613 ± 0.057** | **0.610 ± 0.058** |

![metrics vs K](results/metrics_vs_K.png)

**What we see:**
- More visual words gives better results. The biggest jump is from K=10 to K=50.
- After K=100 the gain is very small. K=100, 200 and 400 are almost the same.
- The best result is **K=400, with 61.2% accuracy**. Random guessing would give 33%.
- Sushi is the hardest class to recognise.

## Confusion Matrix

The diagonal shows correct predictions. At K=400, the correct rates are pizza 68.3%, steak 66.3% and sushi 49.4%.

| K=10 | K=50 | K=100 | K=200 | K=400 |
|---|---|---|---|---|
| ![](results/confusion_K10.png) | ![](results/confusion_K50.png) | ![](results/confusion_K100.png) | ![](results/confusion_K200.png) | ![](results/confusion_K400.png) |

## Top 10 Positive and Negative Images

For every K and every class there is one figure: `results/top10_K{K}_{class}.png`.

- **Positives (green):** the 10 images of this class that the model is most sure about.
- **Hard negatives (red):** the 10 images from other classes that the model most wrongly thinks belong to this class.
- **Easy negatives (blue):** the 10 images from other classes that the model is most sure do *not* belong to this class.

Example: steak, K=200

![](results/top10_K200_steak.png)

## How to Run

```bash
pip install -r requirements.txt
python src/dense_sift_bow.py --data_dir ../data --out_dir results
```

- Put the dataset in a `data` folder next to this folder: `data/train/{pizza,steak,sushi}` and `data/test/{pizza,steak,sushi}`.
- The full run takes about 10 minutes on a CPU.
- All results are saved in `results/`.

## Files

```
src/dense_sift_bow.py   full code
results/                tables, confusion matrices, top-10 images
requirements.txt        library versions
```
