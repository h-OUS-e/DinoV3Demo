"""
Test script to verify DINOv3 model can download and run.
This will download the model weights and test basic functionality.
"""

from PIL import Image
import torch
from transformers import AutoImageProcessor, DINOv3ViTModel, DINOv3ViTConfig
import os
from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()
hf_token = os.getenv("HF_API_KEY")
login(token=hf_token) 

def test_model():
    """Test DINOv3 model download and basic inference."""

    print("=" * 60)
    print("DINOv3 Model Test")
    print("=" * 60)

    # Check CUDA availability
    print(f"\nCUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Model checkpoint - ViT-B/16 (86M parameters)
    # Good balance for RTX 3060 8GB
    ckpt = "facebook/dinov3-vits16-pretrain-lvd1689m"

    print(f"\n{'='*60}")
    print("Loading model and processor...")
    print(f"Checkpoint: {ckpt}")
    print(f"{'='*60}\n")

    # Load processor and model
    processor = AutoImageProcessor.from_pretrained(ckpt)
    print(processor)


    # Load config first to ensure proper model initialization
    config = DINOv3ViTConfig.from_pretrained(ckpt)

    # Try to use accelerate if available, otherwise manual device placement
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        # Try with device_map (requires accelerate)
        model = DINOv3ViTModel.from_pretrained(
            ckpt,
            config=config,
            dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto",
            attn_implementation="sdpa"
        )
        print("Model loaded with accelerate (device_map='auto')")
    except (ValueError, ImportError):
        # Fallback: load without device_map
        print("Loading without accelerate (manual device placement)...")
        model = DINOv3ViTModel.from_pretrained(
            ckpt,
            config=config,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa"
        )
        model = model.to(device)

    print("Model loaded successfully!")
    print(f"Device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    print(f"Patch size: {model.config.patch_size}")
    print(f"Register tokens: {model.config.num_register_tokens}")

    # Check if 0_data folder exists and has images
    data_folder = "0_data"
    if not os.path.exists(data_folder):
        print(f"\nWarning: {data_folder} folder not found!")
        print("Creating a dummy test image instead...")

        # Create dummy image for testing
        import numpy as np
        dummy_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(dummy_img)
    else:
        # Find first image in 0_data folder
        image_files = [f for f in os.listdir(data_folder)
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        if not image_files:
            print(f"\nWarning: No images found in {data_folder}!")
            print("Creating a dummy test image instead...")
            import numpy as np
            dummy_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(dummy_img)
        else:
            img_path = os.path.join(data_folder, image_files[0])
            print(f"\nLoading test image: {img_path}")
            img = Image.open(img_path).convert("RGB")
            print(f"Image size: {img.size}")

    # Process image
    print("\nProcessing image...")
    inputs = processor(images=img, return_tensors="pt").to(model.device)

    # Run inference
    print("Running inference...")
    with torch.inference_mode():
        outputs = model(**inputs)

    # Extract features
    last_hidden_states = outputs.last_hidden_state  # [B, 1 + num_register_tokens + num_patches, C]

    # DINOv3 structure: [CLS token] [Register tokens] [Patch tokens]
    cls_token = last_hidden_states[:, 0, :]  # CLS token
    num_register_tokens = model.config.num_register_tokens
    patch_tokens = last_hidden_states[:, 1 + num_register_tokens:, :]  # Skip CLS + register tokens

    # Calculate patch grid
    num_patches = patch_tokens.shape[1]
    patch_size_hw = int(num_patches ** 0.5)

    print(f"\n{'='*60}")
    print("Success! Model is working.")
    print(f"{'='*60}")
    print("\nOutput shapes:")
    print(f"  Last hidden states: {last_hidden_states.shape} (batch, total_tokens, channels)")
    print(f"  CLS token: {cls_token.shape} (batch, channels)")
    print(f"  Register tokens: {num_register_tokens}")
    print(f"  Patch tokens: {patch_tokens.shape} (batch, num_patches, channels)")
    print(f"\nPatch grid size: {patch_size_hw} x {patch_size_hw}")
    print(f"Feature dimension: {last_hidden_states.shape[2]}")

    if torch.cuda.is_available():
        print(f"\nGPU Memory used: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    print(f"\n{'='*60}")
    print("✓ Model test completed successfully!")
    print(f"{'='*60}\n")

    return True

if __name__ == "__main__":
    test_model()
