# Techniques

## Optimization

### Gradient Descent Variants

| Optimizer | Key Idea |
|---|---|
| SGD (+ momentum) | Basic gradient step; momentum smooths oscillations |
| RMSprop | Adapts per-parameter learning rate using running average of squared gradients |
| Adam | Combines momentum + RMSprop; most common default |

Mini-batch SGD: compute gradient on a small batch (32–512 samples) rather than the full dataset. Balances compute efficiency and gradient noise.

### Mixed-Precision Training (float16 / bfloat16)
Run forward and backward passes in 16-bit floats; keep master weights in float32.

- Halves memory footprint; accelerates matrix multiplications on modern GPUs
- Requires **loss scaling** to prevent underflow of small float16 gradients
- `bfloat16` (used in TPUs and newer NVIDIA GPUs) has wider exponent range than `float16` and is numerically more stable

### float8 Training
Experimental 8-bit floating point for massive-scale models. Requires careful per-tensor scaling.

### int8 Quantization (Inference)
Converts weights (and sometimes activations) to 8-bit integers post-training.

- ~4× memory reduction vs float32; faster inference on supported hardware
- Small accuracy drop; can be partially recovered with quantization-aware training

---

## Distributed Training

### Data Parallelism
Replicate the full model across `N` devices. Each device processes a different mini-batch and gradients are averaged (all-reduce) before the weight update.

- Simplest to implement; scales well with batch size
- Communication cost grows with model size

### Model Parallelism
Shard model variables across a `DeviceMesh` (grid of devices) using a `LayoutMap`.

- Required when a single model is too large to fit on one accelerator
- More complex to set up; used for very large models (100B+ parameters)

---

## Regularization

### L1 / L2 Regularization (Weight Decay)
Add a penalty term to the loss proportional to the magnitude of weights.

- **L2**: penalizes large weights → smooth, diffuse representations
- **L1**: encourages exact zero weights → sparse representations
- Applied via `kernel_regularizer` on individual layers or as an optimizer-level weight decay

### Dropout
During training, randomly set a fraction `p` of activations to zero. At inference time all units are active (outputs scaled by `1 - p`).

- Forces the network to learn redundant representations
- **Recurrent Dropout**: applies the same mask at every timestep (not a new mask per step) — critical for RNNs and LSTMs

### Early Stopping
Monitor validation loss during training. Stop when it stops improving (with a patience window). Save the best weights seen so far.

---

## Data Augmentation

Applies random, label-preserving transformations to training samples to artificially expand the dataset and expose the model to more variation.

Common image augmentations:
- Random horizontal/vertical flips
- Random rotations and zooms
- Random crops and translations
- Color jitter (brightness, contrast, saturation)

In Keras, augmentation layers (e.g., `RandomFlip`, `RandomRotation`) can be inserted directly into the model and are automatically disabled at inference.

---

## Transfer Learning

Reuse representations learned on a large dataset (e.g., ImageNet, large text corpora) for a new, smaller task.

### Feature Extraction
1. Load a pretrained base model (e.g., `VGG16`, `ResNet50`) with `include_top=False`
2. **Freeze** all base weights
3. Run the training data through the frozen base to produce feature vectors (only once)
4. Train a small classifier head on top of those features

Fast and cheap; works well when the new task is similar to the pretrained task.

### Fine-Tuning
1. Start from feature extraction (or train the head first)
2. **Unfreeze** the top N layers of the base model
3. Train end-to-end with a very low learning rate

Allows the base model to adapt its representations to the new domain. Always freeze `BatchNormalization` layers during fine-tuning.

---

## Text and LLM-Specific Techniques

### Subword Tokenization (Byte-Pair Encoding, BPE)
Builds a vocabulary of common subword units by iteratively merging the most frequent pair of symbols.

- Handles rare/unknown words by splitting into known subwords
- Keeps vocabulary manageable (32K–64K tokens typical)

### LoRA (Low-Rank Adaptation)
Instead of updating the full weight matrix `W`, learn a low-rank decomposition `ΔW = A @ B` (where A is `d × r` and B is `r × k`, with `r ≪ d, k`).

- Freeze the original weights; only A and B are updated
- Reduces trainable parameters by 10–1000×
- Drastically lowers GPU memory requirements for LLM fine-tuning

### Instruction Fine-Tuning
Supervised fine-tuning on (instruction, response) pairs to turn a raw language model into an instruction-following assistant.

### RLHF (Reinforcement Learning from Human Feedback)
1. Collect human preference rankings between model outputs
2. Train a **reward model** to predict human preference
3. Fine-tune the LLM using PPO (or similar RL algorithm) to maximize the reward model score

Used to align LLM behavior with human intent (ChatGPT, Claude, Gemini).

### RAG (Retrieval-Augmented Generation)
Retrieve relevant passages from an external knowledge base (vector database) at inference time and include them in the prompt as context.

- Grounds the model's answers in up-to-date or domain-specific knowledge
- Reduces hallucinations without retraining

### Text Decoding Strategies

| Strategy | Description |
|---|---|
| Greedy search | Always pick the highest-probability next token; deterministic but repetitive |
| Temperature sampling | Scale logits by `1/T` before softmax; T < 1 sharpens, T > 1 flattens distribution |
| Top-K sampling | Sample from the K highest-probability tokens only |
| Top-P (nucleus) sampling | Sample from the smallest set of tokens whose cumulative probability ≥ P |

---

## Model Ensembling

Train several different models (different architectures, hyperparameters, or random seeds) and average (or vote on) their predictions.

- Predictions that are wrong in different ways tend to cancel out
- Diversity between models is more important than individual model quality
- Computationally expensive at inference; common in competition settings

---

## Interpretability

### Grad-CAM (Gradient-weighted Class Activation Mapping)
Computes the gradient of the class score with respect to the last convolutional feature map, then pools spatially to produce a heatmap.

- Highlights image regions that most strongly influenced the prediction
- Useful for debugging: if the model attends to background instead of the object, the dataset or training regime is likely flawed
