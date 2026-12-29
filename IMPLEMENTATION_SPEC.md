# PyTorch Implementation Specification

## Phase 1 decisions

### Dataset labels

The ELPV CSV at `data/raw/ELPV/labels.csv` is whitespace-separated and has no
header. It contains a relative image path, a defect probability, and a module
type. The positive-probability-to-defective mapping has been validated against
the dataset counts.

### Reproducible splitting

The initial implementation will perform deterministic stratified 80/10/10
splits with seed 42. The test split will be reused by both models. Group-aware
splitting is not currently possible because no source-module identifier has
been found in the CSV.

### Model boundary

The baseline will use torchvision DenseNet-169 with ImageNet weights and a
binary sigmoid head. The attention module is not yet assumed to match the
article exactly: its spatial self-attention interpretation will be documented
and tested independently.

### Attention interpretation

The paper does not disclose an exact insertion point or a complete executable
module specification. The implemented approximation applies attention after
the final DenseNet-169 feature map:

1. DenseNet-169 final feature map: `B x 1664 x H x W`.
2. 1x1 projections produce Q, K, and V with 32 channels.
3. Flatten spatial positions, `N = H * W`; attention scores have shape
   `B x N x N`.
4. Compute `softmax(QK^T / sqrt(32)) V`.
5. Reshape context to `B x 32 x H x W` and add a 1x1 residual projection.
6. Apply global average pooling and batch normalization.
7. Pass through a 1024-unit ReLU head, dropout 0.4, and one binary logit.

The residual projection is an implementation choice, not a fully specified
paper detail. At 224x224 input DenseNet's final map is 7x7, so this spatial
attention uses 49 tokens and is practical on the target GPU.

### Hardware policy

- AMP is enabled for CUDA-capable runs.
- Development batch size starts at 8.
- The final effective batch size is 32 through batch size 16 plus gradient
  accumulation.
- Data is loaded lazily; it is never preloaded wholesale onto the GPU.

### Not-yet-implemented experiments

Training, Grad-CAM, robustness corruptions, and combined-dataset support are
separate phases. The Phase 1 configuration does not claim those experiments
have been executed.

