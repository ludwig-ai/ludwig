# Semantic Segmentation: UNet, SegFormer, and FPN

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ludwig-ai/ludwig/blob/main/examples/semantic_segmentation/semantic_segmentation.ipynb)

Semantic segmentation assigns a class label to every pixel in an image.
This example trains three different decoder architectures on the **CamSeq01**
urban driving dataset (101 images, 32 semantic classes) and compares their
accuracy/speed trade-offs.

## Decoder comparison

| Decoder     | Architecture                                                               | Recommended encoder                | Approx. extra params       | Best for                                                       |
| ----------- | -------------------------------------------------------------------------- | ---------------------------------- | -------------------------- | -------------------------------------------------------------- |
| `unet`      | Symmetric encoder-decoder with skip connections; configurable `num_stages` | Built-in `unet` encoder            | ~31M (depth 4)             | General purpose baseline, no pretrained backbone needed        |
| `segformer` | Predicts class scores on the native patch grid                             | `dinov2` (DINOv2-base, pretrained) | ~0.4M head + ~86M backbone | Retains patch locations during fine-tuning                     |
| `fpn`       | Feature Pyramid Network top-down pathway with lateral connections          | `efficientnet` (pretrained)        | ~2M head + ~5M backbone    | Fast inference; handles objects at multiple scales efficiently |

## Dataset

[CamSeq01](https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamSeq01/) is a
set of 101 road-scene images captured in Cambridge, UK at 960×720 resolution
with 32 semantic class annotations.

Ludwig ships a built-in downloader — see [`camseq.py`](camseq.py) for the
standalone script or use `from ludwig.datasets import camseq` in Python.

## Config files

| File                     | Decoder     | Notes                                    |
| ------------------------ | ----------- | ---------------------------------------- |
| `config_camseq.yaml`     | `unet`      | Original baseline config                 |
| `config_unet_depth.yaml` | `unet`      | Shows the `num_stages` parameter         |
| `config_segformer.yaml`  | `segformer` | DINOv2 backbone, fine-tuned end-to-end   |
| `config_fpn.yaml`        | `fpn`       | EfficientNet backbone, larger batch size |

## Running the examples

**Prerequisites**: a CUDA-capable GPU. An A100 or equivalent is recommended
for the SegFormer run; the UNet and FPN configs run well on a single V100/3090.

```bash
pip install 'ludwig[vision]'
```

### UNet (configurable depth)

```bash
python camseq.py  # uses config_camseq.yaml (depth 4 by default)
```

Or with the explicit depth config:

```bash
ludwig train --config config_unet_depth.yaml
```

### SegFormer

```bash
ludwig train --config config_segformer.yaml
```

### FPN

```bash
ludwig train --config config_fpn.yaml
```

### UNet depth ablation

```bash
python unet_depth_sweep.py
```

This script trains models with `num_stages` ∈ {2, 3, 4, 5} and prints a
summary table of parameter count vs. best validation loss vs. training time.

### Interactive notebook

Open `semantic_segmentation.ipynb` locally or click the Colab badge above.
The notebook walks through all three decoders and produces side-by-side
visualisations of their predictions.

## Key config parameters

### UNet decoder

```yaml
decoder:
  type: unet
  num_stages: 4    # 2–5; input size must be divisible by 2^num_stages
  num_fc_layers: 0
  conv_norm: batch
```

### SegFormer decoder

The example uses DINOv2's final patch tokens. For a 512×512 image with
14×14 patches, the decoder receives a 36×36 grid. It projects each patch,
adds the combined image context, classifies each location, and bilinearly
upsamples the scores to the mask size.

```yaml
encoder:
  type: dinov2
  reduce_output: null
```

All image encoders accept `reduce_output`. Omitting it keeps the original
backbone behavior, including MLP-Mixer's `avg_pool` setting. An explicit
`mean` or `max` pools over the two spatial axes. With `null`, the combiner
receives a mean vector and the decoder also receives the full grid.
If several inputs supply grids, set `decoder.spatial_input` to the input
feature name. U-Net keeps its skip connections separately.

```yaml
decoder:
  type: segformer
  hidden_size: 256
  dropout: 0.1
```

With a vector alone the decoder learns an 8×8 grid. In that mode,
`feature_map_size: 16` increases the head from about 4.4M to 17M parameters
with this backbone. When the encoder supplies a grid, its resolution determines
the grid size. A timm model must expose a spatial tensor or patch tokens with a
known layout through `forward_features`.

### FPN decoder

```yaml
decoder:
  type: fpn
  num_channels: 256  # lateral projection width at each pyramid level
  num_levels: 4      # number of pyramid levels (typical range 2–5)
```
