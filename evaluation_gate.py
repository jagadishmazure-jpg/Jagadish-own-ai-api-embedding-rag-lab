"""Evaluation gate: retrieval hit-rate on labelled fictional queries."""
from embedding_rag import VectorIndex
i=VectorIndex()
i.add("gpu","GPU memory VRAM decides which model and context length fit")
i.add("cooking","Simmer tomato sauce with garlic basil olive oil")
i.add("weather","Austin weather forecast sunny warm weekend")
i.add("keys","API keys scopes rate limits protect the gateway")
CASES=[("gpu memory model","gpu"),("tomato sauce garlic","cooking"),
       ("sunny weather forecast","weather"),("api key rate limit","keys")]
hits=sum(i.search(q,top_k=1)[0].doc_id==want for q,want in CASES)
print(f"embedding-rag gate: {hits}/{len(CASES)} top-1 hits")
raise SystemExit(0 if hits==len(CASES) else 1)
