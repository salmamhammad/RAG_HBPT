# langgraph/graph.py
from langgraph.graph import StateGraph, END

from langgraph.state import ClinicalState
from langgraph.routing import route_after_confidence, route_after_critic

def build_clinical_graph():
    """Build and return the LangGraph workflow."""
    graph = StateGraph(ClinicalState)

    # 1. Add ALL nodes
    # 2. Set Entry Point
    graph.set_entry_point("prediction")

    # 3. Define Edges
    graph.add_edge("prediction", "confidence")
    
    # Conditional after confidence
    graph.add_conditional_edges(
        "confidence",
        route_after_confidence,
        {
            "high_confidence": "analytics",
            "low_confidence": "reasoning" 
        }
    )
    
    graph.add_edge("analytics", "retrieval")
    graph.add_edge("retrieval", "reasoning")
    graph.add_edge("reasoning", "report")
    
    # The Critic evaluates the report BEFORE human review
    graph.add_edge("report", "critic")
    
    # Conditional after critic (The Agentic Loop)
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "recalculate": "prediction",
            "end": "review"        
        }
    )
    
    graph.add_edge("review", END)

    return graph.compile()