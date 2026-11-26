"""Partie A : create_agent, outils, mémoire, middlewares et RAG."""

import argparse
import os

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    PIIMiddleware,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from models import chat_model
from retrieval import cite, retrieve


@tool
def convertir_temperature(celsius: float) -> float:
    """Convertir une température en degrés Celsius vers Fahrenheit."""
    if celsius < -273.15:
        raise ValueError("température inférieure au zéro absolu")
    return celsius * 9 / 5 + 32


@tool
def rechercher_manuel(question: str) -> str:
    """Rechercher les extraits sourcés des manuels PX-200 et TV-310."""
    return cite(retrieve(question))


@tool
def demo_python(exercice: str) -> str:
    """Exécuter une démonstration fixe avec PythonREPLTool : moyenne ou carres."""
    from langchain_experimental.tools import PythonREPLTool

    examples = {
        "moyenne": "print(sum([12, 15, 18]) / 3)",
        "carres": "print([n**2 for n in range(1, 6)])",
    }
    if exercice not in examples:
        raise ValueError("Choisir moyenne ou carres.")
    return PythonREPLTool().invoke(examples[exercice])


@wrap_model_call
def dynamic_model(request, handler):
    """Sélectionner le modèle approfondi pour un historique de plusieurs tours."""
    if len(request.messages) >= 5:
        return handler(request.override(model=chat_model(advanced=True)))
    return handler(request)


@dynamic_prompt
def prompt_par_contexte(request):
    has_manual = any(t.name == "rechercher_manuel" for t in request.tools)
    if has_manual:
        prompt = "Tu es l’assistant du SAV fictif. Pour dépanner, appelle rechercher_manuel, cite les références retournées et reconnais les informations absentes."
    else:
        prompt = "Tu es l’assistant du TP. Réponds en français et utilise les outils lorsque la question le demande."
    if len(request.messages) > 1:
        prompt += " Appuie-toi sur les tours précédents pour interpréter les questions de suivi."
    return prompt


@wrap_tool_call
def tool_error_handling(request, handler):
    try:
        return handler(request)
    except ValueError as exc:
        return ToolMessage(content=f"Entrée de l’outil invalide : {exc}", tool_call_id=request.tool_call["id"], status="error")
    except Exception:
        return ToolMessage(content="L’outil est indisponible. Réessayer ou demander une précision.", tool_call_id=request.tool_call["id"], status="error")


def build_agent(*, rag=False, web=False):
    tools = [rechercher_manuel] if rag else [convertir_temperature, demo_python]
    if web:
        from langchain_community.tools import DuckDuckGoSearchResults

        tools.append(DuckDuckGoSearchResults(num_results=3))
        if os.getenv("TAVILY_API_KEY"):
            from langchain_tavily import TavilySearch

            tools.append(TavilySearch(max_results=3))
    middleware = [
        PIIMiddleware("email", strategy="redact", apply_to_output=True),
        dynamic_model,
        prompt_par_contexte,
        tool_error_handling,
    ]
    if not rag:
        middleware.append(HumanInTheLoopMiddleware(interrupt_on={"demo_python": {"allowed_decisions": ["approve", "reject"]}}))
    return create_agent(chat_model(), tools, middleware=middleware, checkpointer=InMemorySaver())


def run_demo(*, rag=False, web=False):
    agent = build_agent(rag=rag, web=web)
    config = {"configurable": {"thread_id": "demo-a"}}
    message = input("Vous > ").strip()
    while message:
        result = agent.invoke({"messages": [{"role": "user", "content": message}]}, config=config)
        while result.get("__interrupt__"):
            actions = result["__interrupt__"][0].value["action_requests"]
            decisions = [
                {"type": "approve"} if input(f"Approuver {action['name']} {action['args']} ? [o/N] ").lower() == "o"
                else {"type": "reject", "message": "Exécution refusée."}
                for action in actions
            ]
            result = agent.invoke(Command(resume={"decisions": decisions}), config=config)
        print("Agent >", result["messages"][-1].text)
        message = input("Vous > ").strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rag", action="store_true")
    parser.add_argument("--web", action="store_true")
    options = parser.parse_args()
    run_demo(rag=options.rag, web=options.web)
