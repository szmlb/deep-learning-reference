# Best Practices

## 1. Establish a Common-Sense Baseline First

Before training any model, measure the performance of the simplest possible heuristic:
- Predict the majority class for classification
- Predict the mean value for regression
- For timeseries: predict that tomorrow equals today

If your model cannot beat this baseline, the problem setup, data, or evaluation metric is fundamentally flawed. Fix that first.

---

## 2. Prevent Information Leaks

Strictly separate data into **training, validation, and test sets** and never let information flow backward:

- Never tune hyperparameters based on test set performance — use validation only
- For timeseries and sequential data: validation and test sets must be **strictly posterior** to training data (no shuffling before splitting)
- Apply normalization statistics (mean/std) computed on the training set to the validation and test sets — not the reverse

---

## 3. K-Fold Cross-Validation for Small Datasets

When the dataset is too small to yield statistically reliable validation scores from a single train/val split:

- **K-Fold**: Split data into K folds; train K times, each time holding out a different fold as validation
- **Iterated K-Fold**: Repeat K-fold with different shuffles; average all K×N scores for a more stable estimate
- More expensive computationally, but essential for reliable model selection on small datasets

---

## 4. Modularity, Hierarchy, and Reuse (MHR)

Structure model architectures as repeated, modular blocks arranged in a hierarchy:

- Define a small reusable block (e.g., `Conv → BN → ReLU`)
- Stack blocks with progressively shrinking spatial dimensions and increasing filter depth
- The same hierarchical pattern appears in ResNets, VGGs, U-Nets, and Transformer stacks

MHR enables systematic ablations, easier debugging, and clean scaling.

---

## 5. Use Residual Connections for Deep Networks

Whenever stacking more than a few layers, add the block input directly to its output:

```python
x = layers.Conv2D(64, 3, padding="same", activation="relu")(inputs)
residual = x
x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
x = layers.add([x, residual])
```

- Prevents information loss as depth increases
- Allows gradients to flow unchanged through any depth
- Required for networks deeper than ~10 layers

---

## 6. BatchNormalization Placement and Fine-Tuning

**Placement**: put `BatchNormalization` *after* the linear transform and *before* the activation:

```python
x = layers.Dense(256)(x)
x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)
```

**Fine-tuning**: always freeze `BatchNormalization` layers when fine-tuning a pretrained model. Unfreezing them causes the batch statistics to drift and destabilizes training.

```python
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
```

---

## 7. Find the Overfitting Boundary Before Regularizing

To calibrate model capacity:

1. Build a model large enough to clearly **overfit** the training data (validation loss increases while training loss keeps decreasing)
2. Once you have confirmed overfitting, scale back capacity and/or add regularization (Dropout, L2, data augmentation)

Starting with a too-small model is a common mistake — you cannot tell whether regularization is needed or whether the model simply lacks capacity.

---

## 8. Prioritize Data Quality and Curation

A model can only generalize as well as the density and quality of the training distribution allows. Investing time here yields higher returns than architecture search:

- **Feature engineering**: add domain-knowledge features; remove noisy or irrelevant ones
- **Labeling quality**: clean mislabeled examples; use consistent annotation guidelines
- **Distribution coverage**: ensure the training set covers all modes of the input space the model will encounter at inference

A dataset twice as large often outperforms an architecture twice as complex.

---

## 9. Conduct Ablation Studies

When adding complexity, verify that each component actually contributes:

1. Train the full model
2. Remove one component at a time and retrain
3. If removing X does not hurt performance, X is not load-bearing — remove it

Ablation studies guard against "complexity drift" where a model accumulates components that were useful on an earlier version of the data/architecture but are now redundant.
