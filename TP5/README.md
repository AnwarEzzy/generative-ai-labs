# TP5 — Agentic AI et MCP

Travail pratique sur LangChain, LangGraph, MCP et l'orchestration d'un SAV. Le projet suit les deux notebooks du cours et les démos [mcp-demo](https://github.com/mohamedYoussfi/mcp-demo) et [agent-rag-as-tool-mcp-v2](https://github.com/mohamedYoussfi/agent-rag-as-tool-mcp-v2).

## Installation

Depuis `TP5`, dans PowerShell, avec Python 3.12 recommandé.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Les commandes ci-dessous supposent que `.venv` est activé. Sinon, remplacez `python` par `.\.venv\Scripts\python.exe`.

Le mode `TP5_MODE=demo` utilise un modèle scripté pour reproduire les appels aux outils sans télécharger de LLM. Pour utiliser un véritable modèle, renseignez `TP5_MODE=ollama` dans `.env`, démarrez Ollama et récupérez les modèles avec `ollama pull qwen3:4b` et `ollama pull qwen3:8b`. Les deux noms peuvent être modifiés dans `.env`.

## A — Agents LangChain

```powershell
python langchain_lab.py
python langchain_lab.py --web
python langchain_lab.py --rag
```

- Agent simple et mémoire par conversation. Posez « Bonjour », puis saisissez « Je suis Anwar. » et « Quel est mon prénom ? ».
- Outils et traitement d'erreurs. Essayez « Conversion temperature » puis « Provoque une erreur ». Le modèle est sélectionné selon la longueur de l'historique et le prompt est ajusté au contexte.
- Garde-fou de masquage des adresses e-mail. Pour tester la validation humaine, saisissez « Lance Python » et approuvez ou refusez l'exécution de la démonstration fixe avec `PythonREPLTool`.
- Avec `--web`, essayez « DuckDuckGo : documentation de LangGraph ». Configurez `TAVILY_API_KEY` pour ajouter Tavily et demandez « Tavily : documentation de LangGraph ». Les deux outils exécutent des recherches réseau.
- Avec `--rag`, demandez « Comment configurer le Wi-Fi du PX-200 ? ». Le modèle peut appeler un outil de recherche et restituer une réponse citant le manuel.

## B — LangGraph, Streamlit et Studio

```powershell
python graph_basics.py
python -m streamlit run streamlit_app.py
```

`graph_basics.py` montre l'état, les nœuds, les transitions conditionnelles, une boucle et un checkpoint. Dans Streamlit, essayez « Voyant PX-200 ? », puis « Et le Wi-Fi ? ». Le graphe peut effectuer une recherche dans le manuel avant de répondre.

Pour Studio, ajoutez votre clé LangSmith dans `.env`, puis démarrez le serveur.

```powershell
python -m pip install "langgraph-cli[inmem]==0.4.44"
$env:LOG_COLOR = "false"
langgraph dev --no-browser --no-reload
```

Ouvrez [Studio](https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024), sélectionnez `rag_manuel` et envoyez `{"messages":[{"role":"user","content":"Wi-Fi du PX-200 ?"}]}`. Vérifiez la séquence `agent → tools → agent` et la citation `[PX-200 p. 4]`. [Documentation Studio](https://docs.langchain.com/oss/python/langgraph/studio)

## C — MCP Inspector, agent Python et n8n

Laissez `python mcp_demo.py` tournant dans un terminal. Depuis un second terminal, utilisez le client Python et l'Inspector.

```powershell
python mcp_client.py "Fiche de l'employée Alice"
python mcp_client.py "Catalogue : Wi-Fi du PX-200"
npx @modelcontextprotocol/inspector@v1-latest --cli http://127.0.0.1:24000/mcp --transport http --method tools/list
npx @modelcontextprotocol/inspector@v1-latest --cli http://127.0.0.1:24000/mcp --transport http --method tools/call --tool-name fiche_employe --tool-arg nom=Alice
npx @modelcontextprotocol/inspector@v1-latest --cli http://127.0.0.1:24000/mcp --transport http --method tools/call --tool-name chercher_catalogue --tool-arg "question=Wi-Fi du PX-200"
```

Dans une instance locale de n8n, importez [le workflow JSON](n8n/workflow.json), sélectionnez vos identifiants Ollama dans le nœud **Ollama** et ouvrez le chat. Le nœud **Outils MCP** utilise HTTP Streamable et pointe vers `http://127.0.0.1:24000/mcp`. Si n8n est dans Docker Desktop, cette adresse doit désigner l'hôte du serveur MCP. Pour la démo, démarrez alors `python mcp_demo.py --host 0.0.0.0` sur l'hôte et remplacez `127.0.0.1` par `host.docker.internal` pour les services sur l'hôte. Demandez la fiche d'Alice et regardez la sortie du nœud MCP. [Inspector](https://github.com/modelcontextprotocol/inspector/tree/v1/main) · [Nœud MCP Client Tool](https://docs.n8n.io/integrations/builtin/cluster-nodes/sub-nodes/n8n-nodes-langchain.toolmcp/)

## D — SAV documentaire et garantie

Laissez `python mcp_sav.py` tournant sur le port 24001, puis lancez les deux exemples.

```powershell
python sav_graph.py "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?" --photo-ref img_px200_01
python sav_graph.py "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042."
```

| Demande | Catégorie et agent | Résultat attendu |
| --- | --- | --- |
| Voyant et photo `img_px200_01` | `documentation` · `agent_documentaire` | Alerte papier, figure 2 et page 7 du manuel PX-200 |
| Série `PX200-0042` | `garantie` · `agent_garantie` | Fin de garantie au 30 juin 2028 selon le registre fictif |

L'orchestrateur choisit une seule route selon la demande. L'agent documentaire appelle `rag_multimodal` via MCP. Le serveur effectue une recherche TF-IDF pour le texte ou compare la silhouette de la photo aux figures. Il associe la figure reconnue à son passage et renvoie une réponse avec les références. Ce mécanisme reconnaît les pictogrammes synthétiques fournis, dont `img_px200_02` pour le niveau d'encre. L'agent garantie interroge le registre local en lecture seule. Après l'une ou l'autre route, le résultat repasse par l'orchestrateur qui termine le graphe.

## Vérification

Les deux serveurs MCP doivent tourner pour exécuter `python validate.py`. Le script vérifie la mémoire, le garde-fou, l'erreur d'outil, l'approbation et le refus du REPL, les citations LangChain et Streamlit, les deux outils MCP, les deux figures et le routage SAV.

Le chatbot a aussi été testé via le serveur local de Studio et avec Ollama (`qwen3:4b-instruct-2507-q4_K_M`). Dans les deux essais, la question sur le Wi-Fi du PX-200 a déclenché l'outil et produit une réponse citant la page 4. L'interface de Studio et le workflow n8n restent à tester. L'installation de MCP Inspector depuis npm et la requête DuckDuckGo se sont heurtées à des restrictions réseau. L'appel Tavily nécessite une clé.
