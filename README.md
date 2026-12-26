# Own AI API: Embedding RAG Lab

By Aventure Cloud

## What this teaches
The retrieval half of RAG without any model download: text is tokenized and
hashed into a fixed-size vector (the "hashing trick"), vectors are normalized,
and cosine similarity ranks documents for a query. Chunking long text and
building a cited context block are included.

```
documents -> hash embeddings -> index
query -> hash embedding -> cosine ranking -> top-k cited context
```

## Honest limits
Hash embeddings capture word overlap only — no synonyms, no meaning. A real
system uses a trained embedding model and a vector database, plus evaluation
of recall/groundedness. Documents here are fictional; no network is used.

## Run (offline, standard library only)

```bash
python3 demo.py
python3 evaluation_gate.py
python3 -m unittest discover -s tests -v
# or: ~/.local/bin/uv run --with pytest pytest -q
```

No network, no API keys, no cloud resources, and no third-party packages are used.
