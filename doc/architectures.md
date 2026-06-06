# Architecture Families

## Densely-connected Networks (MLP / Feedforward)

Stacked `Dense` layers with no structural assumption about the input. Each neuron connects to every neuron in the next layer.

- **Use when**: Input is a flat vector (tabular data, embeddings, classifier head on top of a feature extractor).
- **Limitation**: No inductive bias for spatial or sequential structure; poor scaling for raw images or long sequences.

---

## Convolutional Neural Networks (CNN)

Learn local, translation-invariant features via learnable filters (kernels) that slide over the input. The key properties are **local connectivity** and **weight sharing**, making them parameter-efficient for structured inputs.

### CNN 1D
- Input: sequences (text, audio, time-series)
- Learns local patterns within a sliding window
- Faster than RNNs; misses long-range order unless stacked deeply

### CNN 2D
- Input: images (height × width × channels)
- Progressively extracts spatial hierarchies (edges → textures → objects)
- Standard building block: `Conv2D` → `Activation` → `MaxPooling2D`

### CNN 3D
- Input: volumetric data or video (depth/time × height × width × channels)
- Adds a third spatial (or temporal) dimension to the convolution kernel

---

## Recurrent Neural Networks (RNN)

Process sequences step-by-step, maintaining an **internal state** across timesteps. The state acts as a memory of what has been seen so far.

### SimpleRNN
- State is passed from one timestep to the next
- Suffers from **vanishing gradients** over long sequences

### LSTM (Long Short-Term Memory)
- Adds a separate **carry track** (cell state) alongside the hidden state
- Uses **forget, input, and output gates** to control information flow
- Substantially better than SimpleRNN for long-range dependencies

### GRU (Gated Recurrent Unit)
- Simplified version of LSTM with fewer parameters (reset + update gates)
- Often matches LSTM performance at lower computational cost

### Bidirectional RNN
- Runs two RNNs in parallel: one forward, one backward through the sequence
- Output captures both past and future context
- Useful for text understanding; not applicable to real-time/streaming tasks

---

## Transformers

Abandon recurrence entirely. Use **attention mechanisms** to model relationships between all positions in a sequence simultaneously, enabling much better parallelism and long-range dependency modeling.

### Encoder
- Applies **self-attention** (each position attends to all others)
- Produces context-rich representations of the input
- Used for: text classification, named entity recognition, embeddings (BERT, RoBERTa)

### Decoder
- Applies **causal (masked) self-attention** — each position can only attend to previous positions
- Typically paired with an encoder via **cross-attention**
- Used for: language generation (GPT family), machine translation

### Full Encoder-Decoder
- Encoder processes the source; decoder generates the target
- Classic architecture for seq2seq tasks (translation, summarization)

---

## Vision Transformer (ViT)

Applies a standard Transformer encoder to images by splitting them into fixed-size **patches** and treating each patch as a token in a 1D sequence.

- Outperforms CNNs at large scale (large datasets + large model)
- Less inductive bias than CNNs; requires more data or strong augmentation at smaller scale

---

## Generative Models

### Variational Autoencoder (VAE)
- Encoder maps input → **distribution** (mean + variance) over a latent space
- Decoder samples from that distribution and reconstructs the input
- Latent space is continuous and structured — enables smooth interpolation and sampling
- Use for: image generation, latent space manipulation, anomaly detection

### Diffusion Model
- Learns to **denoise** a sample: starts from pure Gaussian noise and iteratively removes noise using a trained denoising network
- Generates images by running this denoising loop (typically hundreds of steps)
- Currently dominant for high-quality image synthesis (Stable Diffusion, DALL-E 3, Imagen)

---

## Large Language Models (LLM) / Foundation Models

Massive Transformer networks pre-trained on large corpora to model language (or multiple modalities). Serve as a general-purpose base that can be adapted via fine-tuning or prompting.

Examples: GPT (decoder-only), BERT (encoder-only), T5 (encoder-decoder), Gemma, PaliGemma

- **Pre-training**: Self-supervised (next-token prediction or masked token prediction)
- **Adaptation**: Instruction fine-tuning, RLHF, LoRA, prompting, RAG

---

## Object Detection

### Two-stage: R-CNN family
1. **Region Proposal Network (RPN)** proposes candidate bounding boxes
2. A classifier scores and refines each proposed region
- High accuracy; slower; used when throughput is not critical

### Single-stage: YOLO / RetinaNet
- Predict bounding boxes and class labels jointly in a single forward pass
- Faster; suited for real-time applications
- RetinaNet introduced **focal loss** to address class imbalance
