from fastapi import APIRouter
from ..models import ChatRequest, ChatResponse
from phase8_langgraph.graph import build_clinical_graph

router = APIRouter(prefix="/chat", tags=["chat"])
app_graph = build_clinical_graph()

@router.post("/ask")
async def ask_question(request: ChatRequest):
    # Load state from memory using session_id
    # (Requires LangGraph MemorySaver/Checkpointer setup)
    state = {"user_query": request.user_query} 
    
    # Run the graph asynchronously
    result = app_graph.invoke(state, config={"configurable": {"thread_id": request.session_id}})
    
    return ChatResponse(
        response=result.get("report"),
        context_used=result.get("rag_context")
    )