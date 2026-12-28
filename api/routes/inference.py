# phase9_api/routes/inference.py

from fastapi import APIRouter, Depends, HTTPException
from ..models import InferenceRequest, InferenceResponse
from ..dependencies import get_encoder, get_personalization, get_causal, get_chroma, get_report_generator
import torch

router = APIRouter(prefix="/inference", tags=["inference"])

@router.post("/predict")
async def predict(request: InferenceRequest,
                  encoder=Depends(get_encoder),
                  personalization=Depends(get_personalization),
                  causal=Depends(get_causal),
                  chroma=Depends(get_chroma),
                  report_gen=Depends(get_report_generator)):
    # 1. Load patient data from DB (mocked)
    # For demonstration, we generate a dummy embedding
    patient_embedding = torch.randn(1, 768)  # would be retrieved from DB

    # 2. Run personalization
    treatment = torch.tensor([[request.treatment]]) if request.treatment is not None else torch.tensor([[0.0]])
    personalization_output = personalization(patient_embedding, treatment)
    pred_treat = personalization_output['pred_treat']
    pred_control = personalization_output['pred_control']
    cate = personalization_output['cate']
    h_treat = personalization_output['h_treat']
    h_control = personalization_output['h_control']

    # 3. Run causal for uncertainty
    causal_output = causal(h_treat, h_control)
    uncertainty = causal_output['uncertainty']
    # confidence = 1 - uncertainty (approximate)
    confidence = float(torch.sigmoid(-uncertainty).item())  # dummy

    # 4. Analytics (mocked)
    analytics = {"descriptive_stats": {"numeric": [{"column": "Age", "mean": 47.9}]}}

    # 5. Retrieval (mocked)
    papers = [{"title": "Rehabilitation in MS", "year": 2022}]

    # 6. Reasoning (mocked)
    reasoning = "Patient may benefit from rehabilitation."

    # 7. Generate report
    patient_data = {
        'embedding_summary': 'Patient with relapsing MS',
        'response': float(pred_treat.item()),
        'cate': float(cate.item()),
        'analytics': analytics,
        'retrieved_papers': papers
    }
    report = report_gen.generate_report(patient_data)

    return InferenceResponse(
        patient_id=request.patient_id,
        prediction={'response': float(pred_treat.item()), 'cate': float(cate.item())},
        confidence=confidence,
        report=report,
        analytics=analytics,
        papers=papers,
        reasoning=reasoning
    )