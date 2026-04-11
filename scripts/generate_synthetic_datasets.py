#!/usr/bin/env python
"""
Generate synthetic image datasets for all 4 domains to enable pipeline testing
without needing large real datasets or Kaggle authentication.
"""
import os
import numpy as np
from pathlib import Path
from PIL import Image
import sys

def generate_dataset(domain_name, base_path, num_images=150, img_size=96, num_classes=10):
    """Generate synthetic images for a domain with realistic properties."""
    domain_path = Path(base_path) / domain_name

    # Remove old synthetic files so reruns always produce the requested size.
    if domain_path.exists():
        for old_file in domain_path.rglob("*"):
            if old_file.is_file() and old_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                try:
                    old_file.unlink()
                except OSError:
                    pass
    
    # Create directory structure
    if domain_name == "nih-chest-xrays":
        # For medical images, create train/test structure
        train_path = domain_path / "train"
        test_path = domain_path / "test"
        train_path.mkdir(parents=True, exist_ok=True)
        test_path.mkdir(parents=True, exist_ok=True)
        
        # Generate grayscale medical images
        np.random.seed(42 + hash(domain_name) % 1000)
        for img_id in range(num_images):
            # Create realistic X-ray-like image (grayscale, with anatomic-like patterns)
            img_array = np.random.rand(256, 256) * 100  # Grayscale range
            
            # Add some structure - circular mask for chest cavity
            y, x = np.ogrid[:256, :256]
            mask = ((x - 128)**2 + (y - 128)**2) <= 80**2
            img_array[mask] = img_array[mask] + np.random.rand(np.sum(mask)) * 50
            
            # Normalize and convert
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)
            img = Image.fromarray(img_array, mode='L')
            
            # Save to train or test
            split = train_path if np.random.rand() > 0.2 else test_path
            img.save(split / f"image_{img_id:05d}.jpg")
        
        print(f"✓ Generated {domain_name}: {num_images} grayscale medical images (256x256)")
        
    elif domain_name == "mvtec-ad":
        # For MVTec, create class folders
        for class_id in range(num_classes):
            class_path = domain_path / f"class_{class_id}"
            class_path.mkdir(parents=True, exist_ok=True)
            
            # Generate industrial-looking color images
            np.random.seed(42 + hash(domain_name) % 1000 + class_id)
            for img_id in range(num_images // num_classes):
                # Create realistic industrial texture
                img_array = np.random.rand(224, 224, 3) * 150 + 50
                
                # Add some structure (like industrial patterns)
                for _ in range(5):
                    x0, y0 = np.random.randint(0, 200, 2)
                    cv_radius = np.random.randint(20, 60)
                    y, x = np.ogrid[:224, :224]
                    mask = ((x - x0)**2 + (y - y0)**2) <= cv_radius**2
                    noise = np.random.rand(*img_array[mask].shape) * 80
                    img_array[mask] = img_array[mask] + noise
                
                img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                img = Image.fromarray(img_array, mode='RGB')
                img.save(class_path / f"image_{img_id:05d}.jpg")
        
        print(f"✓ Generated {domain_name}: {num_images} industrial color images (224x224)")
        
    else:
        # For STL10 and EuroSAT, create flat structure
        domain_path.mkdir(parents=True, exist_ok=True)
        
        if domain_name == "stl10":
            # Natural color images
            np.random.seed(42 + hash(domain_name) % 1000)
            for img_id in range(num_images):
                img_array = np.random.rand(96, 96, 3) * 200 + 20
                
                # Add some structure
                for _ in range(3):
                    x0, y0 = np.random.randint(0, 80, 2)
                    radius = np.random.randint(15, 40)
                    y, x = np.ogrid[:96, :96]
                    mask = ((x - x0)**2 + (y - y0)**2) <= radius**2
                    noise = np.random.rand(*img_array[mask].shape) * 50
                    img_array[mask] = img_array[mask] + noise
                
                img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                img = Image.fromarray(img_array, mode='RGB')
                img.save(domain_path / f"image_{img_id:05d}.jpg")
            
            print(f"✓ Generated {domain_name}: {num_images} natural color images (96x96)")
            
        elif domain_name == "eurosat":
            # Satellite color images
            np.random.seed(42 + hash(domain_name) % 1000)
            for img_id in range(num_images):
                # Satellite images often have distinctive RGB patterns
                img_array = np.zeros((128, 128, 3))
                
                # Create satellite-like patterns (green for vegetation, brown for buildings, blue for water)
                img_array[:, :, 1] = np.random.rand(128, 128) * 150 + 50  # Green
                img_array[:, :, 0] = np.random.rand(128, 128) * 100 + 30  # Red
                img_array[:, :, 2] = np.random.rand(128, 128) * 120 + 40  # Blue
                
                # Add some structure
                for _ in range(3):
                    x0, y0 = np.random.randint(0, 100, 2)
                    radius = np.random.randint(15, 50)
                    y, x = np.ogrid[:128, :128]
                    mask = ((x - x0)**2 + (y - y0)**2) <= radius**2
                    noise = np.random.rand(*img_array[mask].shape) * 80
                    img_array[mask] = img_array[mask] + noise
                
                img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                img = Image.fromarray(img_array, mode='RGB')
                img.save(domain_path / f"image_{img_id:05d}.jpg")
            
            print(f"✓ Generated {domain_name}: {num_images} satellite color images (128x128)")

def main():
    base_path = Path(__file__).parent.parent / "data" / "raw"
    
    domains = {
        "stl10": 2500,
        "eurosat": 2500,
        "nih-chest-xrays": 2500,
        "mvtec-ad": 2500,
    }
    
    print("=" * 60)
    print("Generating Synthetic Datasets")
    print("=" * 60)
    
    for domain, num_images in domains.items():
        try:
            generate_dataset(domain, base_path, num_images=num_images)
        except Exception as e:
            print(f"✗ Failed to generate {domain}: {e}")
            return 1
    
    print("\n" + "=" * 60)
    print("✓ All synthetic datasets generated successfully!")
    print("=" * 60)
    return 0

if __name__ == "__main__":
    sys.exit(main())
