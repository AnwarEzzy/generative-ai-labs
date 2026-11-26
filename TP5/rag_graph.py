"""Partie B2 : modèle → recherche des manuels → réponse, avec boucle d'outils."""

import re

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_lab import rechercher_manuel
from models import chat_model

SYSTEM = (
    "Assistant documentaire francophone. Appelle rechercher_manuel pour chaque question de dépannage. "
    "Reformule la question avec le nom du produit déjà mentionné si nécessaire. "
    "Base tes réponses sur les extraits et conserve leurs citations entre crochets, par exemple "
    "[PX-200 p. 4]. Signale les informations manquantes."
)


def build_graph(*, memory=False):
    tools = [rechercher_manuel]

    def agent(state: MessagesState):
        model = chat_model().bind_tools(tools)
        answer = model.invoke([SystemMessage(content=SYSTEM), *state["messages"]])
        if not answer.tool_calls:
            sources = []
            for message in reversed(state["messages"]):
                if isinstance(message, HumanMessage):
                    break
                if isinstance(message, ToolMessage) and message.name == rechercher_manuel.name:
                    sources.extend(re.findall(r"\[(?:PX-200|TV-310) [^\]\n]+\]", message.text))
            missing = [source for source in dict.fromkeys(sources) if source not in answer.text]
            if missing:
                answer = answer.model_copy(update={"content": f"{answer.text}\n\nSources consultées : {', '.join(missing)}"})
        return {"messages": [answer]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=InMemorySaver() if memory else None)


# Studio fournit son propre checkpointer.
graph = build_graph()
