
from typing import TypedDict
from langgraph.graph import StateGraph


# State shared across all agents
class UnderwritingState(TypedDict):
    verified: bool
    risk_level: str
    prediction: int
    probability: float
    decision: str


# Agent 1: Verification
def verification_agent(state):
    if not state["verified"]:
        state["decision"] = "REJECTED"

    return state


# Agent 2: Risk Assessment
# probability = probability of loan default (class 1)
def risk_agent(state):

    probability = state["probability"]

    if probability <= 0.10:
        state["risk_level"] = "LOW"

    elif probability <= 0.25:
        state["risk_level"] = "MEDIUM"

    else:
        state["risk_level"] = "HIGH"

    return state


# Agent 3: Credit Scoring
def credit_scoring_agent(state):
    return state


# Agent 4: Final Decision
def decision_agent(state):

    if not state["verified"]:
        state["decision"] = "REJECTED"

    elif state["probability"] <= 0.10:
        state["decision"] = "APPROVED"

    elif state["probability"] <= 0.25:
        state["decision"] = "MANUAL_REVIEW"

    else:
        state["decision"] = "REJECTED"

    return state


# Build graph
workflow = StateGraph(UnderwritingState)

workflow.add_node("verification", verification_agent)
workflow.add_node("risk", risk_agent)
workflow.add_node("credit_scoring", credit_scoring_agent)
workflow.add_node("decision", decision_agent)

workflow.set_entry_point("verification")

workflow.add_edge("verification", "risk")
workflow.add_edge("risk", "credit_scoring")
workflow.add_edge("credit_scoring", "decision")

graph = workflow.compile()
