# DINOv3 Image Analysis Demo

Simple, readable code to analyze images using Meta's DINOv3 vision foundation model.

## Features

Three visualization functions for analyzing images (e.g., person in a suit):

1. **PCA Semantic Visualization** - Shows semantic regions as colored "rainbow" map
2. **Attention Maps** - Shows what the model focuses on (face, hands, suit details)
3. **Foreground Segmentation** - Separates person from background

## Requirements

- Python 3.8+
- CUDA-capable GPU (tested on RTX 3060 8GB)
- PyTorch with CUDA support

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Add your image:**
   - Place an image (person in a suit) in the `0_data/` folder
   - Supported formats: `.jpg`, `.jpeg`, `.png`

## Usage

### Option 1: Quick Test (Verify Model Download)

Test that the model can download and run:

```bash
python test_model.py
```

This will:
- Download the DINOv3 model (~330MB)
- Test basic inference
- Show feature shapes and GPU memory usage

### Option 2: Full Demo (All Visualizations)

Run all three visualizations on your image:

```bash
python demo.py
```

This will:
- Load the first image from `0_data/` folder
- Run all three visualization functions
- Save results to `output/` folder

Output files:
- `output/pca_visualization.png` - Semantic regions colored
- `output/attention_maps.png` - Attention from multiple heads
- `output/foreground_segmentation.png` - Person/background separation

## Model Information

**Default Model:** `facebook/dinov2-base` (ViT-B/16)
- Parameters: 86M
- Memory: ~2-3GB VRAM for inference
- Good balance for RTX 3060 8GB

**Alternative Models:**
- `facebook/dinov2-small` - Smaller (21M params), faster
- `facebook/dinov2-large` - Larger (300M params), may be tight on 8GB

## Project Structure

```
DinoV3Demo/
├── 0_data/              # Input images (add your images here)
├── output/              # Generated visualizations
├── requirements.txt     # Python dependencies
├── test_model.py        # Test model download and basic inference
├── demo.py             # Main demo with all visualizations
└── README.md           # This file
```

## How It Works

### 1. PCA Semantic Visualization
- Extracts dense features from each image patch
- Applies PCA to reduce to 3 dimensions
- Maps RGB colors to show semantic similarity
- Similar regions get similar colors automatically

### 2. Attention Maps
- Shows self-attention weights from transformer heads
- Different heads focus on different aspects:
  - Some focus on faces and hands
  - Others focus on objects and textures
  - Some capture global context
- Warmer colors = higher attention

### 3. Foreground Segmentation
- Uses K-means clustering on dense features
- Separates image into 2 clusters (foreground/background)
- No training required - works zero-shot
- Shows person extracted and background separately

## Notes

- First run will download the model (~330MB)
- Model is cached in `~/.cache/huggingface/`
- GPU highly recommended but CPU works (slower)
- Batch size is 1 - safe for 8GB VRAM

## Future Ideas (Backlog)

- Text-based grounding with Grounding DINO
- Interactive GUI for exploring features
- Video processing support
- Multi-image comparison

## References

- [DINOv3 Paper](https://arxiv.org/abs/2304.07193)
- [DINOv3 GitHub](https://github.com/facebookresearch/dinov3)
- [Hugging Face Model](https://huggingface.co/facebook/dinov2-base)
