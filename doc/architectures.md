# Architecture Families

## Densely-connected Networks (MLP / Feedforward)

```mermaid
graph TD
    X["Input x (flat vector)"] --> D1["Dense + ReLU"]
    D1 --> D2["Dense + ReLU"]
    D2 --> Out["Output layer\n(softmax / sigmoid / linear)"]
```

Stacked `Dense` layers with no structural assumption about the input. Each neuron connects to every neuron in the next layer.

$$\mathbf{y}^{(l)} = \text{activation}\!\left(\mathbf{W}^{(l)}\mathbf{y}^{(l-1)} + \mathbf{b}^{(l)}\right)$$

- **Use when**: Input is a flat vector (tabular data, embeddings, classifier head on top of a feature extractor).
- **Limitation**: No inductive bias for spatial or sequential structure; poor scaling for raw images or long sequences.

---

## Convolutional Neural Networks (CNN)

Learn local, translation-invariant features via learnable filters (kernels) that slide over the input. The key properties are **local connectivity** and **weight sharing**, making them parameter-efficient for structured inputs.

### CNN 1D

```mermaid
graph LR
    Seq["Sequence\n(T × C)"] --> C1["Conv1D + ReLU"]
    C1 --> P1["MaxPooling1D"]
    P1 --> C2["Conv1D + ReLU"]
    C2 --> GAP["GlobalAvgPool1D"]
    GAP --> Out["Output"]
```

- Input: sequences (text, audio, time-series)
- Learns local patterns within a sliding window
- Faster than RNNs; misses long-range order unless stacked deeply

### CNN 2D

```mermaid
graph LR
    Img["Input Image\n(H × W × C)"] --> C1["Conv2D + ReLU\n(more channels)"]
    C1 --> P1["MaxPooling2D\n(halves H, W)"]
    P1 --> C2["Conv2D + ReLU\n(more channels)"]
    C2 --> P2["MaxPooling2D"]
    P2 --> GAP["GlobalAvgPool2D\nor Flatten"]
    GAP --> D["Dense"]
    D --> Out["Output"]
```

- Input: images (height × width × channels)
- Progressively extracts spatial hierarchies (edges → textures → objects)
- Standard building block: `Conv2D` → `Activation` → `MaxPooling2D`

### CNN 3D

```mermaid
graph LR
    Vol["Volumetric / Video\n(D × H × W × C)"] --> C1["Conv3D + ReLU"]
    C1 --> P1["MaxPooling3D"]
    P1 --> C2["Conv3D + ReLU"]
    C2 --> GAP["GlobalAvgPool3D"]
    GAP --> Out["Output"]
```

- Input: volumetric data or video (depth/time × height × width × channels)
- Adds a third spatial (or temporal) dimension to the convolution kernel

---

## Recurrent Neural Networks (RNN)

Process sequences step-by-step, maintaining an **internal state** across timesteps. The state acts as a memory of what has been seen so far.

```mermaid
graph LR
    x0["x₀"] --> Cell0["LSTM cell"]
    h_init["h₀ = 0"] --> Cell0
    Cell0 --> h0["h₁"]
    x1["x₁"] --> Cell1["LSTM cell"]
    h0 --> Cell1
    Cell1 --> h1["h₂"]
    x2["x₂"] --> Cell2["LSTM cell"]
    h1 --> Cell2
    Cell2 --> hT["h_T → Output"]
```

### SimpleRNN

$$\mathbf{h}_t = \tanh\!\left(\mathbf{W}_h\,\mathbf{h}_{t-1} + \mathbf{W}_x\,\mathbf{x}_t + \mathbf{b}\right)$$

- Single hidden state passed forward
- Vanishing gradients make it unreliable for sequences longer than ~10–20 steps

### LSTM (Long Short-Term Memory)

Maintains two state vectors: **hidden state** $\mathbf{h}_t$ and **cell state** $\mathbf{c}_t$.

$$\mathbf{f}_t = \sigma\!\left(\mathbf{W}_f\,[\mathbf{h}_{t-1};\,\mathbf{x}_t] + \mathbf{b}_f\right) \quad \text{(forget gate)}$$

$$\mathbf{i}_t = \sigma\!\left(\mathbf{W}_i\,[\mathbf{h}_{t-1};\,\mathbf{x}_t] + \mathbf{b}_i\right) \quad \text{(input gate)}$$

$$\tilde{\mathbf{c}}_t = \tanh\!\left(\mathbf{W}_c\,[\mathbf{h}_{t-1};\,\mathbf{x}_t] + \mathbf{b}_c\right) \quad \text{(candidate cell)}$$

$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t \quad \text{(cell state update)}$$

$$\mathbf{o}_t = \sigma\!\left(\mathbf{W}_o\,[\mathbf{h}_{t-1};\,\mathbf{x}_t] + \mathbf{b}_o\right) \quad \text{(output gate)}$$

$$\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t) \quad \text{(hidden state)}$$

The cell state $\mathbf{c}_t$ flows with only additive interactions → gradients propagate over long sequences without vanishing.

### GRU (Gated Recurrent Unit)

$$\mathbf{r}_t = \sigma\!\left(\mathbf{W}_r\,[\mathbf{h}_{t-1};\,\mathbf{x}_t]\right) \quad \text{(reset gate)}$$

$$\mathbf{z}_t = \sigma\!\left(\mathbf{W}_z\,[\mathbf{h}_{t-1};\,\mathbf{x}_t]\right) \quad \text{(update gate)}$$

$$\tilde{\mathbf{h}}_t = \tanh\!\left(\mathbf{W}_h\,[\mathbf{r}_t \odot \mathbf{h}_{t-1};\,\mathbf{x}_t]\right) \quad \text{(candidate)}$$

$$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

Fewer parameters than LSTM; comparable performance on most tasks.

### Bidirectional RNN

```mermaid
graph TD
    x0["x₀"] & x1["x₁"] & x2["x₂"]

    x0 -->|"fwd"| F1["→ Cell"]
    F1 -->|"fwd"| F2["→ Cell"]
    x1 --> F2
    F2 -->|"fwd"| F3["→ Cell"]
    x2 --> F3

    x2 -->|"bwd"| B3["← Cell"]
    B3 -->|"bwd"| B2["← Cell"]
    x1 --> B2
    B2 -->|"bwd"| B1["← Cell"]
    x0 --> B1

    F1 & B1 --> Out0["concat → ĥ₀"]
    F2 & B2 --> Out1["concat → ĥ₁"]
    F3 & B3 --> Out2["concat → ĥ₂"]
```

- Runs two RNNs in parallel: one forward, one backward through the sequence
- Output $\hat{\mathbf{h}}_t = [\overrightarrow{\mathbf{h}}_t;\,\overleftarrow{\mathbf{h}}_t]$ captures both past and future context

---

## Transformers

Abandon recurrence entirely. Use **attention mechanisms** to model relationships between all positions simultaneously.

### Encoder

```mermaid
graph TD
    Tok["Input Tokens"] --> Emb["Embedding + Positional Encoding"]
    Emb --> MHA["Multi-Head Self-Attention"]
    MHA --> AN1["Add & LayerNorm"]
    AN1 --> FFN["Feed-Forward\n(Dense → GELU → Dense)"]
    FFN --> AN2["Add & LayerNorm"]
    AN2 -->|"× N layers"| MHA
    AN2 --> EncOut["Encoder Output"]
```

- Applies **self-attention** (each position attends to all others)
- Used for: text classification, embeddings (BERT, RoBERTa)

### Decoder (Autoregressive)

```mermaid
graph TD
    TgtTok["Target Tokens (shifted)"] --> DecEmb["Embedding + Positional Encoding"]
    DecEmb --> CausalMHA["Causal Self-Attention\n(masked)"]
    CausalMHA --> AN1["Add & LayerNorm"]
    AN1 --> CrossMHA["Cross-Attention\n(Q from decoder, K/V from encoder)"]
    EncOut["Encoder Output"] --> CrossMHA
    CrossMHA --> AN2["Add & LayerNorm"]
    AN2 --> FFN["Feed-Forward"]
    FFN --> AN3["Add & LayerNorm"]
    AN3 -->|"× N layers"| CausalMHA
    AN3 --> Lin["Linear + Softmax"]
    Lin --> NextTok["Next Token"]
```

- Applies **causal (masked) self-attention** — each position can only attend to previous positions
- Used for: language generation (GPT family), machine translation

---

## Vision Transformer (ViT)

```mermaid
graph TD
    Img["Image (H × W × C)"] --> Split["Split into P×P patches"]
    Split --> Proj["Linear Projection\n(patch embedding)"]
    Proj --> CLS["Prepend [CLS] token"]
    CLS --> PE["+ Positional Embedding"]
    PE --> TEnc["Transformer Encoder\n(× N layers)"]
    TEnc --> CLSout["[CLS] output"]
    CLSout --> Head["MLP Classification Head"]
    Head --> Out["Class Probabilities"]
```

Each image of size $H \times W$ is split into $N = \frac{HW}{P^2}$ patches of size $P \times P$, each projected to dimension $d$:

$$\mathbf{z}_0 = [\mathbf{x}_{cls};\,\mathbf{x}_p^1\mathbf{E};\,\dots;\,\mathbf{x}_p^N\mathbf{E}] + \mathbf{E}_{pos}$$

- Outperforms CNNs at large scale (large datasets + large model)
- Less inductive bias than CNNs; requires more data or strong augmentation at smaller scale

---

## Generative Models

### Variational Autoencoder (VAE)

```mermaid
graph LR
    X["Input x"] --> Enc["Encoder"]
    Enc --> Mu["μ"]
    Enc --> LogVar["log σ²"]
    Mu & LogVar --> Sample["z = μ + σ·ε\n(reparameterization)"]
    Sample --> Dec["Decoder"]
    Dec --> Xhat["Reconstructed x̂"]
```

The VAE loss has two terms:

$$\mathcal{L}_\text{VAE} = \underbrace{\mathbb{E}_{q_\phi(z|x)}\!\left[\log p_\theta(x|z)\right]}_{\text{reconstruction}} - \underbrace{D_\text{KL}\!\left(q_\phi(z|x)\,\|\,p(z)\right)}_{\text{regularization}}$$

The KL term has a closed form for Gaussian $q$:

$$D_\text{KL} = -\frac{1}{2}\sum_{j=1}^{d}\!\left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$

### Diffusion Model

```mermaid
graph LR
    subgraph "Inference (reverse process)"
        zT["z_T ~ N(0,I)"] --> D1["Denoise (step T)"]
        D1 --> D2["Denoise (step T-1)"]
        D2 --> Dots["..."]
        Dots --> x0["x₀ (generated image)"]
    end

    subgraph "Training (forward process)"
        Clean["x₀ (clean image)"] --> Noise["Add noise gradually\n(T steps)"]
        Noise --> zT2["z_T ~ N(0,I)"]
    end
```

The model $\epsilon_\theta$ is trained to predict the noise $\epsilon$ added at each step:

$$\mathcal{L}_\text{diffusion} = \mathbb{E}_{t,\,x_0,\,\epsilon}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$

---

## Large Language Models (LLM) / Foundation Models

```mermaid
graph TD
    Tok["Input Tokens"] --> Emb["Token Embedding + Positional Encoding"]
    Emb --> B1["Transformer Decoder Block 1\n(Causal Attn + FFN + LayerNorm)"]
    B1 --> B2["Transformer Decoder Block 2"]
    B2 --> Dots["..."]
    Dots --> BN["Transformer Decoder Block N"]
    BN --> Head["Linear + Softmax"]
    Head --> Prob["P(next token | context)"]
```

Pre-training objective (next-token prediction):

$$\mathcal{L}_\text{LM} = -\sum_{t=1}^{T} \log P_\theta\!\left(x_t \mid x_1, \dots, x_{t-1}\right)$$

Examples: GPT (decoder-only), BERT (encoder-only), T5 (encoder-decoder), Gemma, PaliGemma

---

## Object Detection

```mermaid
graph TD
    Img["Input Image"] --> BB["Backbone (CNN / ViT)"]
    BB --> FPN["Feature Pyramid Network"]

    subgraph "Two-stage (R-CNN)"
        FPN --> RPN["Region Proposal Network"]
        RPN --> ROI["RoI Align"]
        ROI --> Cls["Classifier + Box Regression"]
    end

    subgraph "Single-stage (YOLO / RetinaNet)"
        FPN --> Head["Detection Head\n(class + box jointly)"]
        Head --> NMS["Non-Maximum Suppression"]
    end
```

### Two-stage: R-CNN family
1. **RPN** proposes candidate bounding boxes
2. A classifier scores and refines each proposed region
- High accuracy; slower; used when throughput is not critical

### Single-stage: YOLO / RetinaNet
- Predict bounding boxes and class labels jointly in a single forward pass
- Faster; suited for real-time applications
- RetinaNet introduced **focal loss** to handle class imbalance:

$$\mathcal{L}_\text{focal} = -\alpha\,(1 - \hat{y})^\gamma \log \hat{y}$$
