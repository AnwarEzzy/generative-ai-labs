"""Partie B1 : état, nœuds, transitions, boucle et checkpoint."""

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


class ReviewState(TypedDict):
    score: int
    attempts: int
    decision: str


def review(state: ReviewState):
    decision = "validé" if state["score"] >= 3 else "à compléter"
    return {"decision": decision}


def supplement(state: ReviewState):
    return {"score": state["score"] + 1, "attempts": state["attempts"] + 1}


builder = StateGraph(ReviewState)
builder.add_node("evaluer", review)
builder.add_node("completer", supplement)
builder.add_edge(START, "evaluer")
builder.add_conditional_edges("evaluer", lambda s: s["decision"], {"validé": END, "à compléter": "completer"})
builder.add_edge("completer", "evaluer")
graph = builder.compile()

if __name__ == "__main__":
    saved = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "bases"}}
    print(graph.get_graph().draw_mermaid())
    for update in saved.stream({"score": 1, "attempts": 0}, config):
        print(update)
    print("Checkpoint :", saved.get_state(config).values)
