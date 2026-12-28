# phase9_api/routes/auth.py

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import APIKeyHeader
import os

router = APIRouter(prefix="/auth", tags=["auth"])

API_KEY = os.getenv("API_KEY", "my-secret-key")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(api_key: str = Depends(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid API Key")
    return api_key

@router.post("/login")
async def login(api_key: str):
    # For simplicity, just check key
    if api_key == API_KEY:
        return {"status": "success", "message": "Authenticated"}
    raise HTTPException(status_code=401, detail="Invalid key")