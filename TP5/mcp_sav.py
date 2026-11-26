"""Serveur documentaire distant de la synthèse SAV."""

import argparse

from mcp.server import MCPServer
from pydantic import BaseModel

from multimodal import document_graph

server = MCPServer("tp5-sav-documentation")


class RAGResult(BaseModel):
    answer: str
    sources: list[str]
    figure: str | None


@server.tool()
def rag_multimodal(question: str, photo_ref: str | None = None) -> RAGResult:
    """Interroger les manuels fictifs et une éventuelle référence photo autorisée."""
    result = document_graph.invoke({"question": question, "photo_ref": photo_ref})
    return RAGResult(answer=result["answer"], sources=result["sources"], figure=result["image"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=24001)
    args = parser.parse_args()
    server.run("streamable-http", host=args.host, port=args.port, stateless_http=True, json_response=True)
