"""Partie D : orchestration LangGraph avec un seul agent par demande."""

import argparse
import asyncio
import json
import os
import re
from datetime import date
from typing import Literal, TypedDict

from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from mcp import Client

from mcp_client import SAV_URL, call_tool
from retrieval import DATA

SERIAL = re.compile(r"\b[A-Z]{2}\d{3}-\d{4}\b", re.IGNORECASE)
PHOTO = re.compile(r"\bimg_[a-z0-9_]+\b", re.IGNORECASE)
Category = Literal["documentation", "garantie"]


class SAVState(TypedDict, total=False):
    question: str
    photo_ref: str | None
    category: Category
    agent: str
    answer: str
    sources: list[str]
    figure: str | None


@tool
def consulter_garantie(numero_serie: str) -> dict:
    """Consulter le registre de démonstration en lecture seule."""
    number = numero_serie.strip().upper()
    with (DATA / "warranties.json").open(encoding="utf-8") as registry:
        record = json.load(registry).get(number)
    if record is None:
        return {"status": "inconnu", "numero_serie": number}
    expiration = date.fromisoformat(record["fin"])
    return {"status": "active" if date.today() <= expiration else "expirée", "numero_serie": number, **record}


def orchestrateur(state: SAVState):
    if state.get("answer"):
        return {}
    question = state["question"]
    warranty = re.search(r"\b(garanti[e]?s?|couvert[e]?|numéro de série)\b", question, re.IGNORECASE)
    photo = PHOTO.search(question)
    return {
        "category": "garantie" if warranty else "documentation",
        "photo_ref": state.get("photo_ref") or (photo.group(0).lower() if photo else None),
    }


async def agent_documentaire(state: SAVState):
    try:
        async with Client(os.getenv("TP5_MCP_SAV_URL", SAV_URL), read_timeout_seconds=25) as client:
            result = await call_tool(client, "rag_multimodal", {"question": state["question"], "photo_ref": state.get("photo_ref")})
    except Exception:
        return {"agent": "agent_documentaire", "answer": "Le serveur documentaire est indisponible. Réessayez plus tard.", "sources": [], "figure": None}
    return {
        "agent": "agent_documentaire",
        "answer": result["answer"],
        "sources": result["sources"],
        "figure": result["figure"],
    }


def agent_garantie(state: SAVState):
    match = SERIAL.search(state["question"])
    if not match:
        reply = "Indiquez le numéro de série (par exemple PX200-0042)."
        sources = []
    else:
        info = consulter_garantie.invoke({"numero_serie": match.group(0)})
        if info["status"] == "inconnu":
            reply = f"Aucun appareil trouvé pour le numéro {info['numero_serie']}."
        else:
            reply = f"Garantie {info['status']} pour {info['produit']} ({info['numero_serie']}). Date de fin : {info['fin']}."
        sources = ["Registre fictif des garanties"]
    return {"agent": "agent_garantie", "answer": reply, "sources": sources}


def next_node(state: SAVState):
    if state.get("answer"):
        return END
    return "agent_garantie" if state["category"] == "garantie" else "agent_documentaire"


builder = StateGraph(SAVState)
builder.add_node("orchestrateur", orchestrateur)
builder.add_node("agent_documentaire", agent_documentaire)
builder.add_node("agent_garantie", agent_garantie)
builder.add_edge(START, "orchestrateur")
builder.add_conditional_edges("orchestrateur", next_node, {
    "agent_documentaire": "agent_documentaire", "agent_garantie": "agent_garantie", END: END,
})
builder.add_edge("agent_documentaire", "orchestrateur")
builder.add_edge("agent_garantie", "orchestrateur")
graph = builder.compile()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orchestrateur SAV LangGraph")
    parser.add_argument("question")
    parser.add_argument("--photo-ref")
    arguments = parser.parse_args()
    request = {"question": arguments.question, "photo_ref": arguments.photo_ref}
    print(json.dumps(asyncio.run(graph.ainvoke(request)), ensure_ascii=False, indent=2))
