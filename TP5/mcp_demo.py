"""Partie C : deux outils de démonstration accessibles en MCP Streamable HTTP."""

import argparse
import os

from mcp.server import MCPServer

from retrieval import cite, retrieve

server = MCPServer("tp5-demo")
EMPLOYEES = {"alice": {"nom": "Alice", "service": "SAV", "anciennete_ans": 4}}


@server.tool()
def fiche_employe(nom: str) -> dict:
    """Consulter le service et l'ancienneté d'un employé fictif."""
    employee = EMPLOYEES.get(nom.strip().casefold())
    return {"trouve": bool(employee), "employe": employee}


@server.tool()
def chercher_catalogue(question: str) -> str:
    """Rechercher une information dans le catalogue fictif des appareils."""
    return cite(retrieve(question, limit=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.getenv("TP5_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=24000)
    args = parser.parse_args()
    server.run("streamable-http", host=args.host, port=args.port, stateless_http=True, json_response=True)
