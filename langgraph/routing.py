# phase8_langgraph/routing.py

from langgraph.state import ClinicalState

def route_after_confidence(state: ClinicalState):
    confidence = state.get('confidence', 0.0)
    if confidence < 0.5:
        return "low_confidence"
    else:
        return "high_confidence"

def route_after_critic(state: ClinicalState):

    if state.get("critic_status") == "FAIL":
        return "recalculate"
    return "end"

def route_user_query(state: ClinicalState):
    """Routes follow-up questions."""
    query = state['user_query'].lower()
    if "what if" in query or "compare" in query:
        return "recalculate_causal"
    elif "side effect" in query or "literature" in query:
        return "retrieval"
    else:
        return "reasoning" 