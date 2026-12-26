"""Hash embeddings + cosine retrieval. Lexical overlap only, by design."""
import hashlib, math, re
from dataclasses import dataclass

__all__ = ["tokenize","embed","cosine","VectorIndex","SearchResult","chunk_text","build_context"]
STOPWORDS = {"the","a","an","and","or","of","to","in","is","for","on","with","how","what"}

def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t not in STOPWORDS]

def embed(text, dim=64):
    """Signed hashing-trick vector, L2-normalized. Empty text -> zero vector."""
    if dim <= 0: raise ValueError("dim must be positive")
    vec = [0.0]*dim
    for token in tokenize(text):
        digest = hashlib.sha256(token.encode()).digest()
        bucket = int.from_bytes(digest[:4],"big") % dim
        vec[bucket] += 1.0 if digest[4] % 2 == 0 else -1.0
    norm = math.sqrt(sum(v*v for v in vec))
    return [v/norm for v in vec] if norm else vec

def cosine(a, b):
    if len(a) != len(b): raise ValueError("vector dimensions differ")
    na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(y*y for y in b))
    if na == 0 or nb == 0: return 0.0
    return sum(x*y for x,y in zip(a,b))/(na*nb)

@dataclass(frozen=True)
class SearchResult:
    doc_id: str; score: float; text: str

class VectorIndex:
    def __init__(self, dim=64):
        if dim <= 0: raise ValueError("dim must be positive")
        self.dim = dim; self._docs = {}
    def __len__(self): return len(self._docs)
    def add(self, doc_id, text, replace=False):
        if not doc_id: raise ValueError("doc_id is required")
        if not str(text).strip(): raise ValueError("document text is empty")
        if doc_id in self._docs and not replace: raise ValueError(f"duplicate doc_id: {doc_id}")
        self._docs[doc_id] = (str(text), embed(text, self.dim))
        return doc_id
    def remove(self, doc_id):
        if doc_id not in self._docs: raise KeyError(doc_id)
        del self._docs[doc_id]
    def search(self, query, top_k=3, min_score=0.0):
        if top_k <= 0: raise ValueError("top_k must be positive")
        q = embed(query, self.dim)
        scored = [SearchResult(d, round(cosine(q,v),6), t) for d,(t,v) in self._docs.items()]
        scored = [s for s in scored if s.score >= min_score]
        return sorted(scored, key=lambda s: (-s.score, s.doc_id))[:top_k]

def chunk_text(text, max_words=40, overlap_words=8):
    if max_words <= 0: raise ValueError("max_words must be positive")
    if not 0 <= overlap_words < max_words: raise ValueError("overlap must be < max_words")
    words = str(text).split()
    if not words: return []
    step = max_words - overlap_words; chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start+max_words]))
        if start + max_words >= len(words): break
    return chunks

def build_context(results):
    """Cited context block a generator prompt could consume."""
    return "\n".join(f"[{r.doc_id}] {r.text}" for r in results)
