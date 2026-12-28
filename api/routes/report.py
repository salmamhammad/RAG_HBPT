# phase9_api/routes/report.py

from fastapi import APIRouter, Depends, HTTPException
from ..models import ReportRequest
from ..dependencies import get_report_generator

router = APIRouter(prefix="/report", tags=["report"])

@router.get("/{patient_id}")
async def get_report(patient_id: str, format: str = "json"):
    # In practice, retrieve from DB
    # For demo, generate a dummy report
    report_text = "Patient demonstrates moderate disability burden. Predicted response: 84%."
    if format == "json":
        return {"patient_id": patient_id, "report": report_text, "format": "json"}
    elif format == "text":
        return {"report": report_text}
    else:
        raise HTTPException(status_code=400, detail="Unsupported format")