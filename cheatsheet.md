# Deep Learning Cheatsheet

## Architecture Families

| Architecture | Data Type | Key Idea |
|---|---|---|
| Densely-connected (MLP) | Vectors / tabular | Fully-connected layers; no structural assumption |
| CNN 1D | Sequences | Local patterns in 1D (e.g., text, audio, time-series) |
| CNN 2D | Images | Translation-invariant spatial hierarchies |
| CNN 3D | Video / volumetric | Spatial + temporal (or depth) hierarchies |
| RNN / LSTM / GRU | Sequences | Recurrent state maintained across timesteps |
| Bidirectional RNN | Sequences | Processes sequence both forward and backward |
| Transformer (Encoder) | Sequences / sets | Global self-attention; used for understanding |
| Transformer (Decoder) | Sequences | Causal self-attention; used for generation |
| Vision Transformer (ViT) | Images | Image patches treated as a 1D token sequence |
| VAE | Images | Learns continuous, structured latent space |
| Diffusion Model | Images | Iterative denoising from noise to image |
| LLM / Foundation Model | Text (+ multimodal) | Massive pre-trained Transformer (GPT, BERT, Gemma…) |
| R-CNN | Images | Two-stage object detection: propose then classify |
| Single-stage detector (YOLO, RetinaNet) | Images | Joint bounding box + class prediction; real-time |

## Key Components

| Component | Purpose |
|---|---|
| Dense layer | Fully-connected linear transform + activation |
| Conv2D | Learnable spatial filter (kernel sliding over image) |
| MaxPooling / GlobalAveragePooling | Spatial downsampling |
| DepthwiseSeparableConv | Leaner conv: splits spatial and channel learning |
| Conv2DTranspose | Learned upsampling (used in decoders, segmentation) |
| SimpleRNN | Basic recurrent cell |
| LSTM | Recurrent cell with forget/input/output gates; handles long sequences |
| GRU | Simplified LSTM with fewer parameters |
| MultiHeadAttention | Selectively weighs positions in a sequence |
| Embedding layer | Maps discrete tokens → dense vectors |
| Positional Encoding (RoPE) | Injects token-order information into Transformers |
| BatchNormalization | Normalizes over a mini-batch; stabilizes training |
| LayerNormalization | Normalizes per-sequence; preferred for text / Transformers |
| Dropout | Randomly zeroes activations during training; reduces overfitting |
| Residual connection | Adds layer input to its output; prevents vanishing gradients |
| MSE / MAE / Huber | Regression losses (MSE sensitive to outliers; MAE robust; Huber balanced) |
| Binary / Categorical Cross-Entropy | Classification losses; match to sigmoid / softmax output respectively |
| Focal Loss | Cross-entropy variant that down-weights easy examples; used for class imbalance |
| KL Divergence | Measures distance between distributions; used as VAE regularization term |

## Techniques

| Technique | Category | Key Idea |
|---|---|---|
| SGD / Adam / RMSprop | Optimization | Mini-batch gradient descent variants |
| Mixed precision (float16/bfloat16) | Training efficiency | Halves memory; accelerates computation |
| int8 quantization | Inference efficiency | 8-bit weights; ~4× memory reduction |
| Data parallelism | Distributed training | Replicate model across devices; split data |
| Model parallelism | Distributed training | Shard model variables across a DeviceMesh |
| L1 / L2 regularization | Regularization | Penalizes large weights |
| Dropout | Regularization | Random activation masking at training time |
| Early stopping | Regularization | Halt training when val loss stops improving |
| Data augmentation | Regularization | Random flips / crops / rotations on images |
| Feature extraction | Transfer learning | Freeze pretrained base; train new head only |
| Fine-tuning | Transfer learning | Unfreeze top layers of pretrained base |
| BPE tokenization | NLP | Subword units; handles rare words efficiently |
| LoRA | LLM fine-tuning | Low-rank weight adapters; drastically reduces GPU memory |
| Instruction fine-tuning / RLHF | LLM alignment | Supervised or reward-based conversational tuning |
| RAG | LLM grounding | Retrieval-augmented generation from a vector DB |
| Greedy / Temperature / Top-K | Text decoding | Strategies for sampling next token |
| Model ensembling | Accuracy boost | Average predictions from diverse models |
| Grad-CAM | Interpretability | Heatmap showing which pixels drove a classification |
