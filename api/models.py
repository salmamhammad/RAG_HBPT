# api/models.py

from pydantic import BaseModel
from typing import Optional, Dict, Any, List

class PatientInput(BaseModel):
    patient_id: str
    data: Dict[str, Any]   

class InferenceRequest(BaseModel):
    patient_id: str
    treatment: Optional[float] = None
    outcome: Optional[float] = None

class InferenceResponse(BaseModel):
    patient_id: str
    prediction: Dict[str, float] 
    confidence: float
    report: str
    analytics: Dict[str, Any]
    papers: List[Dict[str, Any]]
    reasoning: str

class ReportRequest(BaseModel):
    patient_id: str
    format: str = "json" 

class UploadResponse(BaseModel):
    status: str
    message: str
    patient_id: str
    
class ChatRequest(BaseModel):
    session_id: str
    user_query: str

class ChatResponse(BaseModel):
    response: str
    context_used: str