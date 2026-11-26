"""Modèle Ollama ou mode de démonstration déterministe."""

import os
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

load_dotenv()


def demo_mode() -> bool:
    return os.getenv("TP5_MODE", "demo") == "demo"


class DemoModel(BaseChatModel):
    """Réponses scriptées pour vérifier les outils, les traces et la mémoire hors ligne."""

    available_tools: tuple[str, ...] = ()
    label: str = "standard"

    @property
    def _llm_type(self) -> str:
        return "tp5-demo"

    def bind_tools(self, tools: Sequence[Any], **kwargs):
        return self.model_copy(update={"available_tools": tuple(tool.name for tool in tools)})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        latest = messages[-1]
        if isinstance(latest, ToolMessage):
            message = AIMessage(content=latest.text)
        else:
            history = [m.text for m in messages if isinstance(m, HumanMessage)]
            query = history[-1] if history else ""
            self_intro = "Je suis "
            if query.startswith(self_intro):
                reply = f"Bonjour {query.removeprefix(self_intro).rstrip('.')}."
                message = AIMessage(content=reply)
            elif "mon prénom" in query.casefold():
                name = next((q.removeprefix(self_intro).rstrip(".") for q in reversed(history) if q.startswith(self_intro)), "")
                message = AIMessage(content=f"Ton prénom est {name}." if name else "Je ne connais pas ton prénom.")
            else:
                call = self.select_tool(query, history[:-1])
                message = AIMessage(content="" if call else f"Bonjour, je suis l’assistant TP5 ({self.label}).", tool_calls=[call] if call else [])
        return ChatResult(generations=[ChatGeneration(message=message)])

    def select_tool(self, query: str, history: list[str]) -> dict | None:
        command = query.casefold()
        name, args = "", {}
        if "temperature" in command:
            name, args = "convertir_temperature", {"celsius": 22}
        elif "erreur" in command:
            name, args = "convertir_temperature", {"celsius": -500}
        elif "python" in command:
            name, args = "demo_python", {"exercice": "moyenne"}
        elif "alice" in command and "employ" in command:
            name, args = "fiche_employe", {"nom": "Alice"}
        elif "catalogue" in command:
            name, args = "chercher_catalogue", {"question": query}
        elif "duckduckgo" in command:
            name, args = "duckduckgo_results_json", {"query": query}
        elif "tavily" in command:
            name, args = "tavily_search", {"query": query}
        elif any(word in command for word in ("px-200", "tv-310", "manuel", "hdmi", "voyant", "wi-fi", "encre")):
            for product in ("PX-200", "TV-310"):
                if any(product.casefold() in turn.casefold() for turn in reversed(history)) and not any(
                    item in command for item in ("px-200", "tv-310")
                ):
                    query = f"{product} {query}"
                    break
            name, args = "rechercher_manuel", {"question": query}
        if name not in self.available_tools:
            return None
        return {"name": name, "args": args, "id": uuid4().hex}


def chat_model(advanced: bool = False):
    if demo_mode():
        return DemoModel(label="approfondi" if advanced else "standard")
    from langchain_ollama import ChatOllama

    key, default = ("TP5_ADVANCED_MODEL", "qwen3:8b") if advanced else ("TP5_MODEL", "qwen3:4b")
    return ChatOllama(
        model=os.getenv(key, default),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        temperature=0,
        num_predict=480,
    )
