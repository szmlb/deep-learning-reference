# Components

## Core Layers

### Dense
Fully-connected linear transformation followed by an activation function.

$$\mathbf{y} = \text{activation}(\mathbf{W}\mathbf{x} + \mathbf{b})$$

- Parameters scale as $d_\text{in} \times d_\text{out}$
- Used as classifier heads, hidden layers in MLPs, feed-forward sub-layers in Transformers

### Conv1D / Conv2D / Conv3D
Learnable filters (kernels) that slide over the input, computing a dot product at each position.

$$\text{Conv2D:}\quad (f * x)[i,j] = \sum_{m}\sum_{n} x[i+m,\,j+n]\cdot f[m,n]$$

- **Weight sharing**: the same kernel is applied everywhere → fewer parameters than Dense
- **Local connectivity**: each output depends only on a small receptive field
- Parameters scale as $k \times k \times C_\text{in} \times C_\text{out}$ (for 2D)

### MaxPooling2D / GlobalAveragePooling2D
Spatial downsampling layers; no learnable parameters.

$$\text{MaxPool}(x)[i,j] = \max_{(m,n)\in\text{window}} x[i \cdot s + m,\;j \cdot s + n]$$

$$\text{GlobalAvgPool}(x)_c = \frac{1}{H \cdot W}\sum_{i=1}^{H}\sum_{j=1}^{W} x[i,j,c]$$

- **MaxPooling2D**: preserves the strongest activations, discards spatial detail
- **GlobalAveragePooling2D**: collapses spatial dims to a single scalar per channel — common before the classifier head

---

## Advanced Convolutional Layers

### Depthwise Separable Convolution (`SeparableConv2D`)
Splits a standard convolution into two steps:
1. **Depthwise conv**: applies a separate $k \times k$ spatial filter to each input channel independently
2. **Pointwise conv**: $1 \times 1$ conv that mixes channels

Standard conv parameters: $k^2 \cdot C_\text{in} \cdot C_\text{out}$

Separable conv parameters: $k^2 \cdot C_\text{in} + C_\text{in} \cdot C_\text{out}$

The cost ratio is approximately $\frac{1}{C_\text{out}} + \frac{1}{k^2}$, typically 8–9× cheaper for $k=3$.

### Conv2DTranspose
The inverse of Conv2D — **learnable upsampling**.

$$\text{output size} = (H_\text{in} - 1)\cdot s + k - 2p$$

- Expands spatial dimensions (e.g., $7 \times 7 \to 14 \times 14$)
- Used in: image segmentation decoders, VAE decoders, image-to-image translation

---

## Recurrent Cells

### SimpleRNN

$$\mathbf{h}_t = \tanh\!\left(\mathbf{W}_h\,\mathbf{h}_{t-1} + \mathbf{W}_x\,\mathbf{x}_t + \mathbf{b}\right)$$

- Single hidden state passed forward
- Vanishing gradients make it unreliable for sequences longer than ~10–20 steps

### LSTM

Maintains two state vectors: **hidden state** $\mathbf{h}_t$ and **cell state** $\mathbf{c}_t$ (the long-term carry track).

$$\mathbf{f}_t = \sigma\!\left(\mathbf{W}_f\,[\mathbf{h}_{t-1};\,\mathbf{x}_t] + \mathbf{b}_f\right) \quad \text{(forget gate)}$$

$$\mathbf{i}_t = \sigma\!\left(\mathbf{W}_i\,[\mathbf{h}_{t-1};\,\mathbf{x}_t] + \mathbf{b}_i\right) \quad \text{(input gate)}$$

$$\tilde{\mathbf{c}}_t = \tanh\!\left(\mathbf{W}_c\,[\mathbf{h}_{t-1};\,\mathbf{x}_t] + \mathbf{b}_c\right) \quad \text{(candidate cell)}$$

$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t \quad \text{(cell state update)}$$

$$\mathbf{o}_t = \sigma\!\left(\mathbf{W}_o\,[\mathbf{h}_{t-1};\,\mathbf{x}_t] + \mathbf{b}_o\right) \quad \text{(output gate)}$$

$$\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t) \quad \text{(hidden state)}$$

$\odot$ denotes element-wise (Hadamard) product. The cell state $\mathbf{c}_t$ evolves via addition → gradients flow back through long sequences without vanishing.

### GRU

Simplification of LSTM with a single state vector.

$$\mathbf{r}_t = \sigma\!\left(\mathbf{W}_r\,[\mathbf{h}_{t-1};\,\mathbf{x}_t]\right) \quad \text{(reset gate)}$$

$$\mathbf{z}_t = \sigma\!\left(\mathbf{W}_z\,[\mathbf{h}_{t-1};\,\mathbf{x}_t]\right) \quad \text{(update gate)}$$

$$\tilde{\mathbf{h}}_t = \tanh\!\left(\mathbf{W}_h\,[\mathbf{r}_t \odot \mathbf{h}_{t-1};\,\mathbf{x}_t]\right) \quad \text{(candidate)}$$

$$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

Fewer parameters than LSTM; comparable performance on most tasks.

---

## Attention Mechanisms

### Self-Attention

Each position computes query $\mathbf{Q}$, key $\mathbf{K}$, and value $\mathbf{V}$ vectors. The output is a weighted sum of values, where weights come from query-key similarity:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

The $\frac{1}{\sqrt{d_k}}$ scaling prevents the dot products from growing too large (which would push softmax into saturation).

### Multi-Head Attention

Runs $h$ attention heads in parallel, each with its own learned projections $W_i^Q, W_i^K, W_i^V$:

$$\text{head}_i = \text{Attention}\!\left(QW_i^Q,\;KW_i^K,\;VW_i^V\right)$$

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W^O$$

Different heads can attend to different semantic aspects simultaneously.

### Cross-Attention
Queries $Q$ come from the decoder; keys $K$ and values $V$ come from the encoder. Allows the decoder to selectively read from the encoded source.

### Causal (Masked) Attention
Applies an additive mask before softmax so position $t$ cannot attend to positions $> t$:

$$M_{ij} = \begin{cases} 0 & \text{if } j \leq i \\ -\infty & \text{if } j > i \end{cases}$$

$$\text{CausalAttn}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$

Required for autoregressive language generation.

---

## Embeddings

### Embedding Layer
Maps discrete integer tokens (word IDs) to dense continuous vectors:

$$\mathbf{e}_i = \mathbf{E}[i] \in \mathbb{R}^{d}$$

- Parameters: $V \times d$ (vocabulary size × embedding dimension)
- Learns geometric relationships between tokens during training

### Positional Encoding
Transformers have no inherent notion of token order; positional information must be injected explicitly.

**Sinusoidal PE** (original Transformer):

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_\text{model}}}\right)$$

$$PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_\text{model}}}\right)$$

**Rotary Position Encoding (RoPE)**: encodes *relative* position by rotating $Q$ and $K$ vectors in 2D subspaces — used in modern LLMs (LLaMA, Gemma, GPT-NeoX).

---

## Normalization Layers

### BatchNormalization
Normalizes activations over the **batch dimension** (mean/variance computed per feature across the batch):

$$\hat{x}_i = \frac{x_i - \mu_\mathcal{B}}{\sqrt{\sigma_\mathcal{B}^2 + \varepsilon}}, \qquad y_i = \gamma\,\hat{x}_i + \beta$$

where $\mu_\mathcal{B} = \frac{1}{m}\sum x_i$ and $\sigma_\mathcal{B}^2 = \frac{1}{m}\sum(x_i - \mu_\mathcal{B})^2$ over the mini-batch.

- Stabilizes and accelerates training; acts as mild regularization
- Placement: *after* the linear transform, *before* the activation
- During fine-tuning: always **freeze** BatchNormalization layers

### LayerNormalization
Normalizes over the **feature dimension** for each individual sample independently:

$$\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}}, \qquad y = \gamma\,\hat{x} + \beta$$

where $\mu$ and $\sigma^2$ are computed over the feature dimension of a single sample.

- Does not depend on batch statistics → correct at batch size 1
- Preferred for Transformers and recurrent models

---

## Activation Functions

| Function | Formula | Use |
|---|---|---|
| ReLU | $\max(0,\, x)$ | Default for CNNs and MLPs |
| GELU | $x \cdot \Phi(x)$ | Common in Transformers (smoother than ReLU) |
| Sigmoid | $\dfrac{1}{1 + e^{-x}}$ | Binary classification output |
| Softmax | $\dfrac{e^{x_i}}{\sum_j e^{x_j}}$ | Multi-class classification output |
| Tanh | $\dfrac{e^x - e^{-x}}{e^x + e^{-x}}$ | RNN hidden states; outputs in $(-1,\,1)$ |

$\Phi(x)$ is the Gaussian CDF: $\Phi(x) = \frac{1}{2}\left[1 + \text{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right]$

---

## Residual Connections (Skip Connections)

Adds the input of a block directly to its output:

$$\mathbf{y} = F(\mathbf{x}) + \mathbf{x}$$

- Prevents degradation of information as depth increases
- Cures vanishing gradients — ResNet showed 100+ layers become trainable
- Essential best practice whenever stacking more than a few layers

---

## Loss Functions

The loss function $\mathcal{L}$ measures how far the model's predictions $\hat{y}$ are from the true targets $y$. The optimizer minimizes this scalar value via backpropagation.

### Regression

**Mean Squared Error (MSE)**

$$\mathcal{L}_\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

Penalizes large errors heavily; sensitive to outliers.

**Mean Absolute Error (MAE)**

$$\mathcal{L}_\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

More robust to outliers; gradients are constant in magnitude.

**Huber Loss**

$$\mathcal{L}_\delta(y,\hat{y}) = \begin{cases} \frac{1}{2}(y-\hat{y})^2 & |y-\hat{y}| \le \delta \\ \delta\,|y-\hat{y}| - \frac{\delta^2}{2} & \text{otherwise} \end{cases}$$

Best of both: smooth (MSE-like) near zero, robust (MAE-like) for large errors.

### Classification

**Binary Cross-Entropy**

$$\mathcal{L}_\text{BCE} = -\frac{1}{n}\sum_{i=1}^{n}\!\left[y_i \log\hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\right]$$

Use with sigmoid output for binary classification.

**Categorical Cross-Entropy**

$$\mathcal{L}_\text{CE} = -\sum_{k=1}^{K} y_k \log\hat{y}_k$$

Use with softmax output for multi-class classification.

**Focal Loss** (RetinaNet)

$$\mathcal{L}_\text{focal} = -\alpha\,(1-\hat{y})^\gamma\,\log\hat{y}$$

Down-weights easy examples (large $\hat{y}$ for correct class) so the model focuses training on hard negatives.

### Generative / Distribution Matching

**KL Divergence**

$$D_\text{KL}(q\,\|\,p) = \mathbb{E}_q\!\left[\log\frac{q(z)}{p(z)}\right]$$

For Gaussian $q = \mathcal{N}(\mu, \sigma^2)$ vs. prior $p = \mathcal{N}(0, I)$:

$$D_\text{KL} = -\frac{1}{2}\sum_{j=1}^{d}\!\left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$

**VAE Loss**

$$\mathcal{L}_\text{VAE} = \underbrace{\mathbb{E}_{q_\phi(z|x)}\!\left[\log p_\theta(x|z)\right]}_{\text{reconstruction loss}} - \beta\,D_\text{KL}\!\left(q_\phi(z|x)\,\|\,p(z)\right)$$

**Diffusion Denoising Loss**

$$\mathcal{L}_\text{diffusion} = \mathbb{E}_{t,\,x_0,\,\epsilon}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$

MSE between the predicted noise $\epsilon_\theta$ and the actual noise $\epsilon$ added at timestep $t$.

### Key Concepts

- **Loss vs. metric**: The loss must be differentiable (used for gradient descent). A metric (accuracy, F1) is human-readable but may not be differentiable.
- **Choosing a loss**: Match the loss to the output activation — sigmoid → Binary CE, softmax → Categorical CE, linear → MSE/MAE.
- **Label smoothing**: Replace hard $0/1$ targets with $\varepsilon/(K-1)$ and $1-\varepsilon$ to prevent overconfident predictions; improves generalization.
