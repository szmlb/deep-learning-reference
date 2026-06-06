# Components

## Core Layers

### Dense
Fully-connected linear transformation followed by an activation function.

```
output = activation(input @ W + b)
```

- Parameters scale as `input_dim × output_dim`
- Used as classifier heads, hidden layers in MLPs, feed-forward sub-layers in Transformers

### Conv1D / Conv2D / Conv3D
Learnable filters (kernels) that slide over the input, computing a dot product at each position.

- **Weight sharing**: the same kernel is applied everywhere → fewer parameters than Dense
- **Local connectivity**: each output depends only on a small receptive field
- Parameters scale as `kernel_size × input_channels × output_channels`

### MaxPooling2D / GlobalAveragePooling2D
Spatial downsampling layers; no learnable parameters.

- **MaxPooling2D**: takes the maximum value in each pooling window — preserves the strongest activations
- **GlobalAveragePooling2D**: averages each feature map to a single scalar — common before the classifier head

---

## Advanced Convolutional Layers

### Depthwise Separable Convolution (`SeparableConv2D`)
Splits a standard convolution into two steps:
1. **Depthwise conv**: applies a separate spatial filter to each input channel
2. **Pointwise conv**: 1×1 conv that mixes channels

Produces nearly the same accuracy as a regular conv at significantly fewer parameters and FLOPs. Used extensively in efficient architectures (MobileNet, Xception).

### Conv2DTranspose
The inverse of Conv2D — **learnable upsampling**.

- Expands spatial dimensions (e.g., 7×7 → 14×14)
- Used in: image segmentation decoders, VAE decoders, image-to-image translation

---

## Recurrent Cells

### SimpleRNN
```
h_t = tanh(W_h @ h_{t-1} + W_x @ x_t + b)
```
- Single hidden state passed forward
- Vanishing gradients make it unreliable for sequences longer than ~10–20 steps

### LSTM
Maintains two state vectors: **hidden state** `h_t` and **cell state** `c_t`.

- **Forget gate**: what to erase from the cell state
- **Input gate**: what new information to write
- **Output gate**: what to expose as `h_t`

The cell state flows with only additive interactions → gradients propagate over long sequences without vanishing.

### GRU
Simplification of LSTM with a single state vector.

- **Reset gate**: how much of the past state to ignore
- **Update gate**: how much of the new candidate state to blend in

Fewer parameters than LSTM; comparable performance on most tasks.

---

## Attention Mechanisms

### Self-Attention
Each position in the sequence computes a query, key, and value vector. The output at each position is a weighted sum of all values, where weights are determined by query-key dot products (scaled and softmaxed).

```
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
```

Allows any position to directly attend to any other — no distance penalty.

### Multi-Head Attention (`MultiHeadAttention`)
Runs `h` attention heads in parallel, each with its own Q/K/V projections. Outputs are concatenated and projected.

- Different heads can attend to different aspects simultaneously
- Keras: `layers.MultiHeadAttention(num_heads=8, key_dim=64)`

### Cross-Attention
Queries come from the decoder; keys and values come from the encoder. Allows the decoder to selectively read from the encoded source.

### Causal (Masked) Attention
An attention mask prevents each position from attending to future positions. Required for autoregressive language generation.

---

## Embeddings

### Embedding Layer
Maps discrete integer tokens (word IDs) to dense, continuous vectors.

- Parameters: `vocab_size × embedding_dim`
- Learns meaningful geometric relationships between tokens during training
- Keras: `layers.Embedding(input_dim=vocab_size, output_dim=256)`

### Positional Encoding
Transformers have no inherent notion of token order; positional information must be injected explicitly.

- **Sinusoidal PE** (original Transformer): fixed, formula-based encodings added to embeddings
- **Learned PE**: a learnable embedding indexed by position
- **Rotary Position Encoding (RoPE)**: encodes relative position by rotating Q and K vectors — used in modern LLMs (LLaMA, Gemma, GPT-NeoX)

---

## Normalization Layers

### BatchNormalization
Normalizes activations over the **batch dimension** (mean/variance computed per feature across the batch). Adds learnable scale (`γ`) and shift (`β`) parameters.

- Stabilizes and accelerates training; acts as mild regularization
- Placement: typically *after* the linear transform and *before* the activation
- During fine-tuning: always **freeze** BatchNormalization layers

### LayerNormalization
Normalizes over the **feature dimension** for each individual sample independently.

- Does not depend on batch statistics → correct behavior at batch size 1
- Preferred for Transformers and recurrent models (text, time-series)

---

## Activation Functions

| Function | Formula | Use |
|---|---|---|
| ReLU | `max(0, x)` | Default for hidden layers in CNNs and MLPs |
| GELU | `x · Φ(x)` (approx.) | Common in Transformers (smoother than ReLU) |
| Sigmoid | `1 / (1 + e^{-x})` | Binary classification output |
| Softmax | `e^{x_i} / Σ e^{x_j}` | Multi-class classification output |
| Tanh | `(e^x - e^{-x}) / (e^x + e^{-x})` | RNN hidden states; outputs in (−1, 1) |

---

## Residual Connections (Skip Connections)

Adds the input of a block directly to its output:

```
output = F(x) + x
```

- Prevents degradation of information as depth increases
- Cures vanishing gradients in very deep networks (ResNet showed 100+ layers become trainable)
- Essential best practice whenever stacking more than a few layers

---

## Loss Functions

The loss function (objective function) measures how far the model's predictions are from the true targets. The optimizer minimizes this scalar value via backpropagation.

### Regression

| Loss | Formula | Notes |
|---|---|---|
| Mean Squared Error (MSE) | `mean((y - ŷ)²)` | Penalizes large errors heavily; sensitive to outliers |
| Mean Absolute Error (MAE) | `mean(|y - ŷ|)` | More robust to outliers; gradients are constant in magnitude |
| Huber | MSE for small errors, MAE for large | Best of both: smooth near zero, robust far from zero |

### Classification

| Loss | Use case | Notes |
|---|---|---|
| Binary Cross-Entropy | Binary classification (sigmoid output) | `−(y log ŷ + (1−y) log(1−ŷ))` |
| Categorical Cross-Entropy | Multi-class (one-hot labels, softmax output) | `−Σ y_i log ŷ_i` |
| Sparse Categorical Cross-Entropy | Multi-class (integer labels) | Same as categorical CE, avoids one-hot encoding |
| Focal Loss | Class-imbalanced detection (e.g., RetinaNet) | Down-weights easy examples: `−(1−ŷ)^γ log ŷ` |

### Generative / Distribution Matching

| Loss | Use case | Notes |
|---|---|---|
| KL Divergence | VAE regularization term | Measures how far the learned distribution is from the prior `N(0,1)` |
| Reconstruction Loss + KL | VAE total loss | `reconstruction_loss + β × KL_loss` |
| Denoising MSE | Diffusion model training | MSE between predicted noise and actual noise added at each timestep |

### Key Concepts

- **Loss vs. metric**: The loss must be differentiable (used for gradient descent). A metric (accuracy, F1) is human-readable but may not be differentiable.
- **Choosing a loss**: Match the loss to the output activation — sigmoid → binary CE, softmax → categorical CE, linear → MSE/MAE.
- **Label smoothing**: Replace hard `0/1` targets with `ε/(K-1)` and `1-ε` to prevent overconfident predictions; improves generalization.
