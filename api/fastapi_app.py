# api/fastapi_app.py

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import auth, upload, inference, report, websocket

app = FastAPI(title="Clinical Foundation AI API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(upload.router)
app.include_router(inference.router)
app.include_router(report.router)
app.include_router(websocket.router)

@app.get("/health")
async def health():
    return {"status": "ok"}