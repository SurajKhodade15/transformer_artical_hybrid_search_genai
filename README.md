# Transformer Article — Hybrid Retrieval Demo

This repository contains a small demo that builds a hybrid (dense + sparse) retrieval pipeline over the "Attention is All You Need" paper and runs retrieval-augmented generation (RAG) queries with an OpenAI chat model.

The project is implemented as a single Jupyter notebook (`attention_is_all_you_need.ipynb`) that:

- loads the PDF of the paper,
- splits it into chunks,
- creates OpenAI embeddings for each chunk,
- stores embeddings in a Chroma vectorstore (for dense retrieval),
- builds a BM25 sparse retriever from the same chunks,
- composes a hybrid/ensemble retriever, and
- runs a RetrievalQA chain using a Chat model.

## Repository structure

- `attention_is_all_you_need.ipynb` — Main demo notebook (loads PDF, builds index, runs queries).
- `attention-is-all-you-need-Paper.pdf` — The original paper PDF (used as the corpus).
- `requirements.txt` — Python dependencies for the demo.
- `.env` — Optional environment file (not checked in; used for API keys). See `.gitignore`.
- `venv/` — (Optional) local virtual environment; ignored by git.

## Technologies used

- Python 3.10+ (recommended) or later
- LangChain (high-level orchestration for LLMs and RAG)
- langchain-community (community retrievers, connectors)
- langchain-openai (OpenAI LLM and embeddings integration)
- Chroma (vector database)
- rank_bm25 (sparse BM25 retriever)
- pypdf (PDF parsing)
- openai (OpenAI Python client)
- tiktoken, numpy, pandas (utilities)
- Jupyter Notebook for interactive demo

All pinned requirements are in `requirements.txt`.

## Quick setup (Windows / PowerShell)

1. Clone or open this repository.

2. Create and activate a virtual environment (PowerShell):

```powershell
python -m venv venv
# If PowerShell blocks execution, run this once in the current session:
# Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process -Force
.\venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Add your OpenAI API key. Create a `.env` file in the repo root with the following content:

```
OPENAI_API_KEY=sk-...
```

The repository includes `.gitignore` that already excludes `venv` and `.env`. Do not commit secrets.

## Running the demo

Start Jupyter and open the notebook:

```powershell
python -m notebook
```

Open `attention_is_all_you_need.ipynb` and run cells top-to-bottom. The notebook flow is:

1. Load environment variables (`python-dotenv` loads `.env`).
2. Use `PyPDFLoader` to load `attention-is-all-you-need-Paper.pdf`.
3. Split the document with `RecursiveCharacterTextSplitter` (chunk_size=1000, overlap=200).
4. Create OpenAI embeddings with `text-embedding-3-small` via `OpenAIEmbeddings`.
5. Create a `Chroma` vectorstore from documents.
6. Create a dense retriever from Chroma and a sparse BM25 retriever from the same chunks.
7. Combine them using `EnsembleRetriever` (weights can be tuned, e.g. [0.6, 0.4]).
8. Build a `RetrievalQA` chain using a chat model (the notebook uses `ChatOpenAI(model='gpt-4o-mini')`).
9. Run queries and inspect the returned answer + source documents metadata.

## Key notebook notes and parameters

- Embeddings model: The notebook uses `text-embedding-3-small`. You can switch to another embedding model (cost/quality tradeoff).
- Chat model: `gpt-4o-mini` is used by default — change to any supported Chat model in your account.
- Chroma persistence: The notebook calls `Chroma.from_documents(...)` without a `persist_directory`, so the vectorstore is in-memory by default. To persist between runs, pass `persist_directory="./chroma_db"` and call `vectorstore.persist()` (see Chroma docs).
- BM25: `BM25Retriever.from_documents(docs, k=5)` builds a simple sparse retriever over the same chunks. Tune `k` for more/less context.
- Ensemble weights: The hybrid retriever `EnsembleRetriever(retrievers=[dense, bm25], weights=[0.6, 0.4])` lets you tune importance between dense and sparse signals.

## Example query

After the chain is created, change the query string and run the cell. Example used in the notebook:

```python
query = "Explain self-attention in Transformer"
resp = qa_chain(query)
print(resp["result"])
for doc in resp["source_documents"]:
    print(doc.metadata)
```

## Common issues & troubleshooting

- Missing packages / installation failures: Ensure you activated the virtual environment and installed `requirements.txt`. If a package fails to build, check the error message — some packages may require a compiler toolchain depending on platform.
- OpenAI auth errors: Verify `OPENAI_API_KEY` is set in `.env` and that you restarted the kernel after setting it. You can also set it directly in the environment before launching Jupyter: `setx OPENAI_API_KEY "sk-..."` (or `powershell` session export).
- Chroma issues: If Chroma fails to start or persist, try installing a specific `chromadb` version compatible with your environment. Consider using `persist_directory` to avoid losing the index.
- Rate limits / cost: Embeddings and chat calls consume API quota. Use smaller embedding models for experimentation and reduce calls by persisting vectorstores.

## Safety, security and costs

- Keep API keys secret. `.env` is already in `.gitignore`.
- Be aware of OpenAI billing for both embeddings and chat completions. Use small models for demos.

## Next steps / improvements

- Add `persist_directory` to Chroma to reuse the index between runs.
- Add CLI script to build index and query from the terminal.
- Add unit tests for text splitting and retriever composition.
- Add caching or rate-limiting for batch embedding calls.

## Credits

This demo uses the paper "Attention is All You Need" as example content. The notebook and code are a small demo to illustrate hybrid retrieval with LangChain.

---

If you want, I can:

- persist the vectorstore in the repo and update the notebook to load/save it,
- add a small CLI script to run queries from PowerShell, or
- add a `requirements-dev.txt` and a simple test harness for the core functions.
