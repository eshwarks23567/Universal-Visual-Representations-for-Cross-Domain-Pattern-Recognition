"""
API routes for multi-domain image inference.
"""
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from backend.app.api.inference import get_inference_engine

router = APIRouter(prefix="/inference", tags=["inference"])


@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Upload an image and get multi-domain predictions.
    
    Returns:
    - domain_predictions: Confidence scores for each domain
    - top_domain: Most likely domain
    - embedding_stats: Embedding dimension and statistics
    """
    try:
        # Read file
        contents = await file.read()
        
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="Empty file")
        
        if len(contents) > 10 * 1024 * 1024:  # 10MB limit
            raise HTTPException(status_code=413, detail="File too large (max 10MB)")
        
        # Run inference
        engine = get_inference_engine()
        result = engine.infer(contents)
        
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Inference failed"))
        
        return JSONResponse(result)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@router.get("/domains")
async def get_domains():
    """Get list of supported domains."""
    engine = get_inference_engine()
    return {"domains": engine.domains}


@router.get("/health")
async def health():
    """Check if inference engine is ready."""
    try:
        engine = get_inference_engine()
        return {"status": "ready", "device": str(engine.device)}
    except Exception as e:
        return JSONResponse(
            {"status": "error", "message": str(e)},
            status_code=503
        )
