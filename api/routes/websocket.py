# phase9_api/routes/websocket.py

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter(tags=["websocket"])

@router.websocket("/ws/reason/{patient_id}")
async def websocket_reason(websocket: WebSocket, patient_id: str):
    await websocket.accept()
    try:
        # Simulate streaming steps
        steps = ["Starting prediction...", "Computing CATE...", "Retrieving papers...", "Generating report..."]
        for step in steps:
            await websocket.send_text(step)
            await asyncio.sleep(0.5)
        await websocket.send_text("Report generated successfully.")
    except WebSocketDisconnect:
        print(f"Client {patient_id} disconnected")