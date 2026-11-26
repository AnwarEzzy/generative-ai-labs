"""Scénarios d'acceptation du TP. Démarrer les deux serveurs MCP avant ce script."""

import asyncio
import os

from langgraph.types import Command
from streamlit.testing.v1 import AppTest

os.environ["TP5_MODE"] = "demo"

from graph_basics import graph as basics
from langchain_lab import build_agent
from mcp_client import DEMO_URL, ask_demo, call_tool
from mcp import Client
from sav_graph import graph as sav


def validate_langchain():
    agent = build_agent()
    config = {"configurable": {"thread_id": "validation"}}

    def ask(message):
        return agent.invoke({"messages": [{"role": "user", "content": message}]}, config=config)

    ask("Je suis Anwar.")
    assert "Anwar" in ask("Quel est mon prénom ?")["messages"][-1].text
    assert "71.6" in ask("Conversion temperature")["messages"][-1].text
    assert "zéro absolu" in ask("Provoque une erreur")["messages"][-1].text
    result = ask("Mon email est test@example.com.")
    assert "test@example.com" not in result["messages"][-2].text
    assert "approfondi" in result["messages"][-1].text
    assert ask("Lance Python")["__interrupt__"]
    rejected = agent.invoke(Command(resume={"decisions": [{"type": "reject", "message": "Refus validé"}]}), config=config)
    assert "Refus validé" in rejected["messages"][-1].text
    assert ask("Lance Python")["__interrupt__"]
    approved = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=config)
    assert "15.0" in approved["messages"][-1].text

    rag = build_agent(rag=True)
    cited = rag.invoke(
        {"messages": [{"role": "user", "content": "Wi-Fi du PX-200 ?"}]},
        config={"configurable": {"thread_id": "rag-check"}},
    )
    assert "[PX-200 p. 4]" in cited["messages"][-1].text
    print("A — mémoire, outils, modèle dynamique, garde-fou, refus, approbation et RAG : OK")


def validate_langgraph():
    assert basics.invoke({"score": 1, "attempts": 0}) == {"score": 3, "attempts": 2, "decision": "validé"}
    app = AppTest.from_file("streamlit_app.py", default_timeout=45).run()
    app.chat_input[0].set_value("Voyant PX-200 ?").run()
    assert not app.exception and "[PX-200 p. 7]" in app.markdown[-1].value
    app.chat_input[0].set_value("Et le Wi-Fi ?").run()
    assert not app.exception and "[PX-200 p. 4]" in app.markdown[-1].value
    print("B — boucle LangGraph et chatbot Streamlit avec question de suivi : OK")


async def validate_mcp_and_sav():
    url = os.getenv("TP5_MCP_DEMO_URL", DEMO_URL)
    async with Client(url) as client:
        assert {item.name for item in (await client.list_tools()).tools} == {"fiche_employe", "chercher_catalogue"}
        assert "PX-200 p. 4" in str(await call_tool(client, "chercher_catalogue", {"question": "Wi-Fi du PX-200"}))
    response = await ask_demo("Fiche de l’employée Alice", url)
    assert "Alice" in response["messages"][-1].text and "SAV" in response["messages"][-1].text
    print("C — découverte et appels des deux outils via MCP Streamable HTTP : OK")

    requests = [
        ({"question": "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?", "photo_ref": "img_px200_01"},
         "documentation", "agent_documentaire", "PX-200 fig. 2 (p. 7)"),
        ({"question": "Que signifie le pictogramme ?", "photo_ref": "img_px200_02"},
         "documentation", "agent_documentaire", "PX-200 fig. 3 (p. 9)"),
        ({"question": "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042."},
         "garantie", "agent_garantie", "2028-06-30"),
        ({"question": "Est-ce sous garantie ?"},
         "garantie", "agent_garantie", "Indiquez le numéro"),
    ]
    for input_state, category, agent, expected in requests:
        nodes = []
        async for event in sav.astream(input_state, stream_mode="updates"):
            nodes.extend(event)
        assert nodes == ["orchestrateur", agent, "orchestrateur"], nodes
        result = await sav.ainvoke(input_state)
        assert result["category"] == category and expected in result["answer"], result
    print("D — deux images distinctes, garantie, demande de numéro et retour à l’orchestrateur : OK")


if __name__ == "__main__":
    validate_langchain()
    validate_langgraph()
    asyncio.run(validate_mcp_and_sav())
