from embedding_rag import VectorIndex, build_context
i=VectorIndex()
i.add("gpu","GPU memory VRAM decides which model and context length fit on a T4 or A100")
i.add("cooking","Simmer the tomato sauce with garlic basil and olive oil")
i.add("weather","Austin weather forecast sunny warm weekend")
for q in ("which GPU memory fits a model","tomato garlic sauce"):
    results=i.search(q,top_k=2); print(q,"->",[(r.doc_id,r.score) for r in results])
print(build_context(i.search("gpu memory",top_k=1)))
assert i.search("gpu memory model",top_k=1)[0].doc_id=="gpu"
print("demo ok (hash embeddings = word overlap only, offline)")
