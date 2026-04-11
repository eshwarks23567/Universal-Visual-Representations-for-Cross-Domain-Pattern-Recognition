"""
Batch test script for multi-domain inference endpoint.
Tests all domains with multiple samples and generates a quick report.
"""
import json
import pathlib
from collections import defaultdict

import requests
import numpy as np


def collect_images(root: pathlib.Path, limit: int) -> list[pathlib.Path]:
    """Collect up to `limit` images recursively from a domain folder."""
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    files: list[pathlib.Path] = []
    for pattern in exts:
        files.extend(root.rglob(pattern))
    files = sorted(files)
    return files[:limit]


def batch_test_inference(
    api_url: str = "http://localhost:8000/api/v1/inference/predict",
    samples_per_domain: int = 2,
) -> dict:
    """Test inference on multiple images per domain."""
    
    domains = ["stl10", "eurosat", "nih_chest_xray", "mvtec_ad"]
    domain_paths = {
        "stl10": pathlib.Path("data/raw/stl10"),
        "eurosat": pathlib.Path("data/raw/eurosat"),
        "nih_chest_xray": pathlib.Path("data/raw/nih-chest-xrays"),
        "mvtec_ad": pathlib.Path("data/raw/mvtec-ad"),
    }
    domain_labels = {
        "stl10": 0,
        "eurosat": 1,
        "nih_chest_xray": 2,
        "mvtec_ad": 3,
    }
    domain_names_readable = {
        "stl10": "Natural Images",
        "eurosat": "Satellite Imagery",
        "nih_chest_xray": "Medical X-ray",
        "mvtec_ad": "Industrial",
    }
    
    results = defaultdict(list)
    summary = {
        "total_tests": 0,
        "total_correct": 0,
        "per_domain": {},
        "failures": [],
    }
    
    session = requests.Session()

    for domain in domains:
        domain_path = domain_paths[domain]
        if not domain_path.exists():
            print(f"⚠️  Domain path not found: {domain_path}")
            continue
        
        # Get sample images (recursive, since some datasets are nested).
        images = collect_images(domain_path, samples_per_domain)
        
        if not images:
            print(f"⚠️  No images found in {domain}")
            continue
        
        correct = 0
        confidences = []
        
        print(f"\n🧪 Testing {domain_names_readable[domain]} ({len(images)} samples)...")
        
        for img_path in images:
            try:
                with open(img_path, "rb") as f:
                    files = {"file": (img_path.name, f, "image/jpeg")}
                    response = session.post(api_url, files=files, timeout=(5, 30))
                
                if response.status_code != 200:
                    summary["failures"].append({
                        "domain": domain,
                        "image": img_path.name,
                        "error": f"HTTP {response.status_code}",
                    })
                    continue
                
                data = response.json()
                top_domain = data.get("top_domain", "")
                confidence = data.get("reliability", {}).get("max_probability", 0.0)
                
                # Check if correct
                is_correct = top_domain == domain
                if is_correct:
                    correct += 1
                    print(f"  ✅ {img_path.name}: {domain_names_readable[top_domain]} ({confidence:.2%})")
                else:
                    print(f"  ❌ {img_path.name}: {domain_names_readable[top_domain]} ({confidence:.2%})")
                    summary["failures"].append({
                        "domain": domain,
                        "image": img_path.name,
                        "predicted": top_domain,
                        "confidence": float(confidence),
                    })
                
                confidences.append(confidence)
                results[domain].append({
                    "image": img_path.name,
                    "predicted": top_domain,
                    "correct": is_correct,
                    "confidence": float(confidence),
                })
            
            except Exception as e:
                summary["failures"].append({
                    "domain": domain,
                    "image": img_path.name,
                    "error": str(e),
                })
                print(f"  ❌ {img_path.name}: ERROR - {e}")
        
        # Domain summary
        domain_acc = correct / len(images) if images else 0.0
        avg_conf = np.mean(confidences) if confidences else 0.0
        
        summary["per_domain"][domain] = {
            "accuracy": float(domain_acc),
            "avg_confidence": float(avg_conf),
            "samples": len(images),
            "correct": correct,
        }
        
        summary["total_tests"] += len(images)
        summary["total_correct"] += correct
    
    # Overall accuracy
    overall_acc = summary["total_correct"] / summary["total_tests"] if summary["total_tests"] > 0 else 0.0
    summary["overall_accuracy"] = float(overall_acc)
    
    return summary


def main():
    print("=" * 70)
    print("🚀 BATCH INFERENCE TEST SUITE")
    print("=" * 70)
    
    summary = batch_test_inference(samples_per_domain=2)
    
    print("\n" + "=" * 70)
    print("📊 TEST SUMMARY")
    print("=" * 70)
    
    print(f"\n📈 Overall Accuracy: {summary['overall_accuracy']:.2%} ({summary['total_correct']}/{summary['total_tests']} correct)")
    
    print("\n🎯 Per-Domain Results:")
    for domain, stats in summary["per_domain"].items():
        domain_names = {
            "stl10": "Natural Images",
            "eurosat": "Satellite Imagery",
            "nih_chest_xray": "Medical X-ray",
            "mvtec_ad": "Industrial",
        }
        print(f"  • {domain_names[domain]}")
        print(f"    Accuracy: {stats['accuracy']:.2%} ({stats['correct']}/{stats['samples']})")
        print(f"    Avg Confidence: {stats['avg_confidence']:.2%}")
    
    if summary["failures"]:
        print(f"\n⚠️  {len(summary['failures'])} Failures:")
        for failure in summary["failures"][:5]:  # Show first 5
            print(f"  • {failure['domain']}/{failure['image']}: {failure.get('predicted', 'ERROR')}")
        if len(summary["failures"]) > 5:
            print(f"  ... and {len(summary['failures']) - 5} more")
    
    print("\n" + "=" * 70)
    print(f"✨ Test complete in batch mode")
    print("=" * 70)
    
    # Save detailed results
    results_file = pathlib.Path("artifacts/test_results.json")
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n💾 Detailed results saved to {results_file}")


if __name__ == "__main__":
    main()
