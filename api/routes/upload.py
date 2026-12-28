# phase9_api/routes/upload.py

from fastapi import APIRouter, Depends, UploadFile, File, HTTPException
from ..models import UploadResponse, PatientInput
from ..dependencies import get_encoder
import pandas as pd
import tempfile
import os
from phase1_ingestion.loader import DataLoader

router = APIRouter(prefix="/upload", tags=["upload"])

@router.post("/csv")
async def upload_csv(file: UploadFile = File(...), api_key: str = Depends(auth.verify_api_key)):
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Phase 1: ingest
        loader = DataLoader(cache_dir="./data/cache")
        data = loader.load(tmp_path, source_type="csv")
        # Here you would store the extracted features in a patient DB.
        # For now, we just return a message.
        return UploadResponse(status="success", message="CSV ingested", patient_id=tmp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)