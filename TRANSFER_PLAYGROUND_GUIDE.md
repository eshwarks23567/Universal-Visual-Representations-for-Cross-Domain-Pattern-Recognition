# Transfer Learning Playground — Quick Guide

## What is it?

The **Transfer Learning Playground** is an interactive drag-and-drop interface that lets you:

1. **Upload any image** (JPG, PNG, WebP)
2. **Get real-time embeddings** using a trained DINO model
3. **See multi-domain predictions** showing confidence across all 4 domains
4. **Understand transfer patterns** — how your image transfers across visual domains

## How to Use

### Step 1: Start the Backend (if using inference)
```bash
uvicorn backend.app.main:app --reload --port 8000
```

### Step 2: Start the Frontend
```bash
cd frontend
npm run dev
```

### Step 3: Navigate to Dashboard
Open [http://localhost:3000](http://localhost:3000) and scroll down to **"Transfer Learning Playground"** section.

## Your First Image

### Upload an Image
- **Drag & drop** any image into the uploader zone, OR
- **Click** the zone to browse your computer

### View Results
The playground will show:

1. **Image Preview** — Your uploaded image
2. **Domain Transfer Scores** — Confidence percentages for:
   - 🖼️ **STL10** (Natural Images)
   - 🛰️ **EuroSAT** (Satellite Imagery)
   - 🏥 **NIH** (Medical X-ray)
   - ⚙️ **MVTec** (Industrial)

3. **Embedding Statistics**:
   - **Dim**: 384 (DINO embedding size)
   - **Norm**: Magnitude of embedding vector
   - **Mean / Std**: Statistical properties

## Example Scenarios

### Scenario 1: Real Photo (Natural Image)
Upload a photo of a dog, car, or person.
- **Expected**: High confidence on STL10 ✅
- **Why**: STL10 contains natural object images

### Scenario 2: Satellite Image
Upload a satellite map or drone photo.
- **Expected**: High confidence on EuroSAT ✅
- **Why**: EuroSAT trained on satellite data

### Scenario 3: X-Ray or Medical Image
Upload a medical X-ray or scan.
- **Expected**: High confidence on NIH ✅
- **Why**: NIH trained on chest X-rays

### Scenario 4: Industrial/Manufacturing Photo
Upload a photo of machinery, textures, or industrial scene.
- **Expected**: High confidence on MVTec ✅
- **Why**: MVTec trained on industrial anomaly detection

## What the Scores Mean

**Domain Transfer Scores** show how well the image "matches" each domain:
- **High score (e.g., 85%)**: Image characteristics strongly align with that domain
- **Low score (e.g., 5%)**: Image is different from that domain's pattern
- **Balanced (e.g., 25% each)**: Image has properties from multiple domains

## API Usage (Advanced)

Upload via command line:
```bash
curl -X POST -F "file=@image.jpg" \
  http://localhost:8000/api/v1/inference/predict
```

**Response:**
```json
{
  "success": true,
  "domain_predictions": {
    "stl10": 0.85,
    "eurosat": 0.10,
    "nih_chest_xray": 0.03,
    "mvtec_ad": 0.02
  },
  "top_domain": "stl10",
  "embedding_stats": {
    "dim": 384,
    "norm": 45.2,
    "mean": 0.12,
    "std": 0.98
  }
}
```

## Troubleshooting

### Upload button disabled?
- ✅ Make sure backend API is running on port 8000
- ✅ Check [http://localhost:8000/health](http://localhost:8000/health)

### "Network error"?
- ✅ Backend not running — start with `uvicorn backend.app.main:app --reload --port 8000`
- ✅ Check backend console for errors

### Image not processing?
- ✅ File too large — keep under 10MB
- ✅ Unsupported format — use JPG, PNG, or WebP
- ✅ Corrupted file — try a different image

### Predictions don't make sense?
- ✅ Normal with synthetic data — real data produces better results
- ✅ Model trained on only 600 images (150 per domain)
- ✅ Run full pipeline with real datasets for production-grade results

## Technical Details

### Model Used
- **DINO** (Self-Distillation with No Labels)
- **Architecture**: ViT-Small, Patch 16×16
- **Embedding Dim**: 384
- **Training**: 2 epochs on 4 domains

### Inference Pipeline
1. Load image and convert to RGB
2. Apply standard transforms (resize, normalize)
3. Pass through DINO encoder
4. Generate 384-dim embedding
5. Domain classifier predicts probabilities
6. Return scores and statistics

### Performance
- **Inference time**: ~50–200ms per image (CPU) or ~20ms (GPU)
- **Memory**: ~500MB for model + image batch
- **Accuracy**: Synthetic data gives ~25% (random for 4 classes); real data ~70–90%

## Next Steps

1. **Test with diverse images** — try different domains
2. **Understand transfer patterns** — see which images transfer well between domains
3. **Analyze embeddings** — use embedding stats to understand representation quality
4. **Fine-tune for your use case** — modify training configs and re-run pipeline

## Resources

- **Dashboard**: [http://localhost:3000](http://localhost:3000)
- **API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Main README**: See [../README.md](../README.md)
- **Pipeline Details**: Section 6 in README

---

**Questions?** Check the main README or inspect the TransferPlayground component in `frontend/components/TransferPlayground.tsx`.
