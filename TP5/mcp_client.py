"""Client MCP et agent LangChain pour les deux outils de la partie C."""

import asyncio
import json
import os
import sys

from langchain.agents import create_agent
from langchain_core.tools import tool
from mcp import Client

from models import chat_model

DEMO_URL = "http://127.0.0.1:24000/mcp"
SAV_URL = "http://127.0.0.1:24001/mcp"


async def call_tool(client: Client, name: str, arguments: dict):
    result = await client.call_tool(name, arguments)
    if result.is_error:
        raise RuntimeError(f"Échec de l’outil MCP {name}")
    if result.structured_content is not None:
        return result.structured_content
    return "\n".join(part.text for part in result.content if part.type == "text")


async def ask_demo(question: str, url: str = DEMO_URL):
    async with Client(url, read_timeout_seconds=15) as client:
        names = {tool_item.name for tool_item in (await client.list_tools()).tools}
        if not {"fiche_employe", "chercher_catalogue"} <= names:
            raise RuntimeError("Le serveur ne propose pas les outils du TP5 C.")

        @tool
        async def fiche_employe(nom: str) -> str:
            """Obtenir la fiche d'un employé fictif par son prénom."""
            result = await call_tool(client, "fiche_employe", {"nom": nom})
            return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

        @tool
        async def chercher_catalogue(question: str) -> str:
            """Trouver des références dans le catalogue fictif."""
            result = await call_tool(client, "chercher_catalogue", {"question": question})
            return result.get("result", str(result)) if isinstance(result, dict) else result

        agent = create_agent(
            chat_model(), [fiche_employe, chercher_catalogue],
            system_prompt="Pour une question sur un employé ou un appareil, appelle le bon outil MCP.",
        )
        return await agent.ainvoke({"messages": [{"role": "user", "content": question}]})


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Fiche de l'employée Alice"
    response = asyncio.run(ask_demo(question, os.getenv("TP5_MCP_DEMO_URL", DEMO_URL)))
    print(response["messages"][-1].text)
