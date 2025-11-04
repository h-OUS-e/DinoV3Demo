"""
DINOv3 Image Analysis Demo

This script demonstrates three key visualization functions:
1. PCA Semantic Visualization - Shows semantic regions as colored map
2. Attention Maps - Shows what the model focuses on
3. Foreground Segmentation - Separates person from background

Simple, readable code with matplotlib visualizations.
"""

from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, DINOv3ViTModel
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from scipy import signal
import os
from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()
hf_token = os.getenv("HF_API_KEY")
login(token=hf_token) 


class DINOv3Analyzer:
    """Simple DINOv3 image analyzer with three visualization functions."""

    def __init__(self, model_checkpoint="facebook/dinov3-vits16-pretrain-lvd1689m"):
        """
        Initialize the DINOv3 analyzer.

        Args:
            model_checkpoint: Hugging Face model checkpoint to use
        """
        print(f"Loading DINOv3 model: {model_checkpoint}")

        # Load processor and model
        self.processor = AutoImageProcessor.from_pretrained(model_checkpoint)

        # Try to use accelerate if available, otherwise manual device placement
        device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            # Try with device_map (requires accelerate)
            self.model = DINOv3ViTModel.from_pretrained(
                model_checkpoint,
                dtype=torch.float16 if device == "cuda" else torch.float32,
                device_map="auto",
                attn_implementation="sdpa"
            )
            print("Model loaded with accelerate (device_map='auto')")
        except (ValueError, ImportError):
            # Fallback: load without device_map
            print("Loading without accelerate (manual device placement)...")
            self.model = DINOv3ViTModel.from_pretrained(
                model_checkpoint,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                attn_implementation="sdpa"
            )
            self.model = self.model.to(device)

        self.model.eval()

        print(f"Model loaded on {device}")
        print(f"Patch size: {self.model.config.patch_size}")
        print(f"Register tokens: {self.model.config.num_register_tokens}")

        # Store last processed image and features
        self.image = None
        self.features = None
        self.patch_features = None  # Patch features only (without CLS and register)
        self.attention_maps = None

    def load_image(self, image_path):
        """
        Load and process an image.

        Args:
            image_path: Path to the image file

        Returns:
            PIL Image object
        """
        print(f"Loading image: {image_path}")
        self.image = Image.open(image_path).convert("RGB")
        return self.image

    def extract_features(self):
        """
        Extract features and attention maps from the image.

        Returns:
            Dictionary with patch_features and attention_maps
        """
        if self.image is None:
            raise ValueError("No image loaded! Call load_image() first.")

        print("Extracting features...")

        # Process image
        inputs = self.processor(images=self.image, return_tensors="pt").to(self.model.device)

        # Run inference
        # Note: Try to get attentions if the model supports it
        with torch.inference_mode():
            outputs = self.model(**inputs, output_hidden_states=True, output_attentions=True)

        # Extract features
        # DINOv3 structure: [CLS token] [Register tokens] [Patch tokens]
        last_hidden_states = outputs.last_hidden_state  # [B, 1 + num_register + num_patches, C]
        num_register_tokens = self.model.config.num_register_tokens

        # Get only patch features (skip CLS + register tokens)
        patch_features = last_hidden_states[:, 1 + num_register_tokens:, :]

        # Get attention maps from last layer
        # Check if attentions are available
        if hasattr(outputs, 'attentions') and outputs.attentions is not None and len(outputs.attentions) > 0:
            attention_maps = outputs.attentions[-1]  # [B, heads, tokens, tokens]
            print(f"Patch features extracted: {patch_features.shape}")
            print(f"Attention maps: {attention_maps.shape}")
        else:
            # DINOv3 models don't return attention maps by default
            # We'll use feature similarity as a proxy
            print(f"Patch features extracted: {patch_features.shape}")
            print("Note: Model doesn't support attention maps, will use feature similarity")
            attention_maps = None

        # Store for later use
        self.features = last_hidden_states  # Store full features
        self.patch_features = patch_features  # Store only patch features
        self.attention_maps = attention_maps

        if attention_maps is not None:
            return {
                "patch_features": patch_features,
                "attention_maps": attention_maps
            }
        else:
            return {
                "patch_features": patch_features,
                "attention_maps": None
            }

    def visualize_pca(self, output_path="output/pca_visualization.png"):
        """
        Function 1: PCA Semantic Visualization

        Creates a "rainbow" visualization where different colors represent
        different semantic regions (person, suit, background, etc.)

        Args:
            output_path: Path to save the visualization

        Returns:
            Path to saved visualization
        """
        if self.patch_features is None:
            self.extract_features()

        print("\n[1/3] Creating PCA semantic visualization...")

        # Get patch features only (CLS and register tokens already removed)
        features = self.patch_features[0].cpu().numpy()  # [num_patches, C]

        # Calculate patch grid size
        num_patches = features.shape[0]
        patch_size = int(np.sqrt(num_patches))

        # Apply PCA to reduce to 3 components (RGB)
        pca = PCA(n_components=3)
        pca_features = pca.fit_transform(features)  # [tokens, 3]

        # Normalize to [0, 1] for RGB
        pca_features = (pca_features - pca_features.min(axis=0)) / \
                       (pca_features.max(axis=0) - pca_features.min(axis=0))

        # Reshape to image
        pca_image = pca_features.reshape(patch_size, patch_size, 3)

        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Original image
        axes[0].imshow(self.image)
        axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
        axes[0].axis('off')

        # PCA visualization
        axes[1].imshow(pca_image)
        axes[1].set_title("PCA Semantic Map\n(Different colors = different semantic regions)",
                         fontsize=14, fontweight='bold')
        axes[1].axis('off')

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"✓ PCA visualization saved to: {output_path}")
        return output_path

    def visualize_attention(self, output_path="output/attention_maps.png", num_heads=6):
        """
        Function 2: Attention Map Visualization

        Shows what the model focuses on by visualizing attention weights
        from different attention heads.

        Args:
            output_path: Path to save the visualization
            num_heads: Number of attention heads to visualize

        Returns:
            Path to saved visualization
        """
        if self.attention_maps is None:
            self.extract_features()

        # Check if we still don't have attention maps
        if self.attention_maps is None:
            print("\n[2/3] Attention maps not available - trying alternative approach...")
            return self._visualize_attention_fallback(output_path)

        print("\n[2/3] Creating attention map visualization...")

        # Get attention from CLS token to patch tokens only
        # attention_maps: [B, heads, tokens, tokens]
        # DINOv3 structure: [CLS] [Register] [Patches]
        # We want CLS attention to patches, skipping register tokens
        num_register_tokens = self.model.config.num_register_tokens
        attention = self.attention_maps[0, :, 0, 1 + num_register_tokens:]  # [heads, num_patches]
        attention = attention.cpu().numpy()

        # Calculate patch grid size
        num_patches = attention.shape[1]
        patch_size = int(np.sqrt(num_patches))

        # Select heads to visualize (evenly spaced)
        total_heads = attention.shape[0]
        if num_heads > total_heads:
            num_heads = total_heads

        head_indices = np.linspace(0, total_heads - 1, num_heads, dtype=int)

        # Create visualization
        fig, axes = plt.subplots(2, num_heads // 2 + 1, figsize=(15, 6))
        axes = axes.flatten()

        # Original image
        axes[0].imshow(self.image)
        axes[0].set_title("Original Image", fontsize=12, fontweight='bold')
        axes[0].axis('off')

        # Attention maps
        for i, head_idx in enumerate(head_indices):
            ax = axes[i + 1]

            # Reshape attention to image
            attn_map = attention[head_idx].reshape(patch_size, patch_size)

            # Display
            im = ax.imshow(attn_map, cmap='jet', interpolation='bilinear')
            ax.set_title(f"Attention Head {head_idx}", fontsize=10)
            ax.axis('off')

            # Add colorbar
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Hide unused subplots
        for j in range(i + 2, len(axes)):
            axes[j].axis('off')

        plt.suptitle("Attention Maps - What the model focuses on",
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"✓ Attention maps saved to: {output_path}")
        return output_path

    def _visualize_attention_fallback(self, output_path="output/attention_maps.png"):
        """
        Fallback method for attention visualization using feature similarity.

        When attention maps are not available from the model, we compute
        similarity between CLS token and patch tokens as a proxy.

        Args:
            output_path: Path to save the visualization

        Returns:
            Path to saved visualization
        """
        print("Computing feature-based attention proxy...")

        # Get features
        # DINOv3 structure: [CLS token] [Register tokens] [Patch tokens]
        features = self.features[0]  # [tokens, C]
        cls_token = features[0:1]  # [1, C]
        patch_tokens = self.patch_features[0]  # [num_patches, C] - already filtered

        # Compute cosine similarity between CLS and patches
        cls_norm = F.normalize(cls_token, p=2, dim=1)
        patches_norm = F.normalize(patch_tokens, p=2, dim=1)
        similarity = torch.mm(cls_norm, patches_norm.t())[0]  # [num_patches]

        # Calculate patch grid size
        num_patches = similarity.shape[0]
        patch_size = int(np.sqrt(num_patches))

        # Reshape to image
        similarity_map = similarity.cpu().numpy().reshape(patch_size, patch_size)

        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Original image
        axes[0].imshow(self.image)
        axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
        axes[0].axis('off')

        # Similarity map (proxy for attention)
        im = axes[1].imshow(similarity_map, cmap='jet', interpolation='bilinear')
        axes[1].set_title("Feature Similarity Map\n(Proxy for attention - warmer = more similar to global)",
                         fontsize=14, fontweight='bold')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"✓ Feature similarity map saved to: {output_path}")
        print("  (Note: Using feature similarity as proxy since attention maps unavailable)")
        return output_path

    def visualize_foreground_segmentation(self, output_path="output/foreground_segmentation.png"):
        """
        Function 3: Foreground Segmentation

        Separates the foreground (person) from the background using
        probabilistic scoring with LogisticRegression and median filtering.

        Args:
            output_path: Path to save the visualization

        Returns:
            Path to saved visualization
        """
        if self.patch_features is None:
            self.extract_features()

        print("\n[3/3] Creating foreground segmentation...")

        # Get patch features only (CLS and register tokens already removed)
        features = self.patch_features[0].cpu().numpy()  # [num_patches, C]

        # Calculate patch grid size
        num_patches = features.shape[0]
        patch_size = int(np.sqrt(num_patches))

        # Use K-means to get initial clusters
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
        labels = kmeans.fit_predict(features)

        # Determine which cluster is foreground (usually center of image)
        center_idx = (patch_size // 2) * patch_size + (patch_size // 2)
        fg_label = labels[center_idx]

        # Create binary labels for LogisticRegression
        y = (labels == fg_label).astype(int)

        # Train LogisticRegression classifier
        clf = LogisticRegression(random_state=42, max_iter=1000)
        clf.fit(features, y)

        # Get foreground probability scores
        fg_proba = clf.predict_proba(features)[:, 1]

        # Reshape to 2D grid
        fg_score = fg_proba.reshape(patch_size, patch_size)

        # Apply median filtering to smooth the scores
        fg_score_mf = signal.medfilt2d(fg_score, kernel_size=3)

        # Create binary mask by thresholding
        mask = (fg_score_mf > 0.5).astype(float)

        # Upsample mask to original image size
        mask_tensor = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)
        img_size = self.image.size[1], self.image.size[0]  # height, width
        mask_upsampled = F.interpolate(
            mask_tensor,
            size=img_size,
            mode='bilinear',
            align_corners=False
        )[0, 0].numpy()

        # Create visualization
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        # Original image
        axes[0].imshow(self.image)
        axes[0].set_title("Original Image", fontsize=12, fontweight='bold')
        axes[0].axis('off')

        # Foreground probability heatmap
        im = axes[1].imshow(fg_score_mf, cmap='viridis')
        axes[1].set_title("Foreground Probability\n(Warmer = Higher probability)",
                         fontsize=12, fontweight='bold')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        # Overlay mask on image (foreground)
        img_array = np.array(self.image)
        overlay = img_array.copy()
        overlay = overlay * mask_upsampled[:, :, np.newaxis]
        axes[2].imshow(overlay.astype(np.uint8))
        axes[2].set_title("Foreground Only", fontsize=12, fontweight='bold')
        axes[2].axis('off')

        # Background only
        background = img_array * (1 - mask_upsampled[:, :, np.newaxis])
        axes[3].imshow(background.astype(np.uint8))
        axes[3].set_title("Background Only", fontsize=12, fontweight='bold')
        axes[3].axis('off')

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"✓ Foreground segmentation saved to: {output_path}")
        return output_path

    def analyze_image(self, image_path, output_dir="output"):
        """
        Run all three visualization functions on an image.

        Args:
            image_path: Path to the image file
            output_dir: Directory to save visualizations

        Returns:
            Dictionary with paths to all visualizations
        """
        # Load image
        self.load_image(image_path)

        # Extract features once
        self.extract_features()

        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Run all visualizations
        results = {
            "pca": self.visualize_pca(f"{output_dir}/pca_visualization.png"),
            "attention": self.visualize_attention(f"{output_dir}/attention_maps.png"),
            "segmentation": self.visualize_foreground_segmentation(
                f"{output_dir}/foreground_segmentation.png"
            )
        }

        print("\n" + "=" * 60)
        print("✓ All visualizations completed successfully!")
        print("=" * 60)
        print("\nOutput files:")
        for name, path in results.items():
            print(f"  - {name}: {path}")

        return results


def main():
    """Main function to run the demo."""

    print("=" * 60)
    print("DINOv3 Image Analysis Demo")
    print("=" * 60)

    # Find first image in 0_data folder
    data_folder = "0_data"

    if not os.path.exists(data_folder):
        print(f"\nError: {data_folder} folder not found!")
        print(f"Please create {data_folder}/ and add an image of a person in a suit.")
        return

    image_files = [f for f in os.listdir(data_folder)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_files:
        print(f"\nError: No images found in {data_folder}!")
        print(f"Please add an image to {data_folder}/ folder.")
        return

    # Use first image
    image_path = os.path.join(data_folder, image_files[0])

    print(f"\nAnalyzing image: {image_path}")
    print("=" * 60)

    # Create analyzer with DINOv3 model
    # Using ViT-S/16 for RTX 3060 8GB - good balance of speed and quality
    analyzer = DINOv3Analyzer(model_checkpoint="facebook/dinov3-vits16-pretrain-lvd1689m")

    # Run all visualizations
    results = analyzer.analyze_image(image_path)

    print("\nDone! Check the output/ folder for visualizations.")


if __name__ == "__main__":
    main()
