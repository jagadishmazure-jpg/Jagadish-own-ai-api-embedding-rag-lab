import unittest
from embedding_rag import *
def make():
    i=VectorIndex()
    i.add("gpu","GPU memory VRAM decides which model and context length fit on a T4 or A100")
    i.add("cooking","Simmer the tomato sauce with garlic basil and olive oil")
    i.add("weather","Austin weather forecast sunny warm weekend")
    return i
class TestEmbeddingRag(unittest.TestCase):
    def test_tokenize_lowercases_and_drops_stopwords(self):
        self.assertEqual(tokenize("The GPU and the VRAM"),["gpu","vram"])
    def test_embed_dimension(self): self.assertEqual(len(embed("hello world",dim=32)),32)
    def test_embed_normalized(self):
        v=embed("gpu memory model"); self.assertAlmostEqual(sum(x*x for x in v),1.0,places=6)
    def test_embed_empty_is_zero(self): self.assertTrue(all(x==0 for x in embed("the and of")))
    def test_embed_deterministic(self): self.assertEqual(embed("gpu"),embed("gpu"))
    def test_cosine_identical_is_one(self):
        v=embed("gpu memory"); self.assertAlmostEqual(cosine(v,v),1.0,places=6)
    def test_cosine_zero_vector(self): self.assertEqual(cosine([0,0],[1,0]),0.0)
    def test_cosine_dim_mismatch(self):
        with self.assertRaises(ValueError): cosine([1],[1,2])
    def test_search_top_hit(self):
        self.assertEqual(make().search("which GPU memory fits a model",top_k=1)[0].doc_id,"gpu")
    def test_search_cooking(self):
        self.assertEqual(make().search("tomato garlic sauce",top_k=1)[0].doc_id,"cooking")
    def test_search_top_k_limit(self): self.assertEqual(len(make().search("gpu",top_k=2)),2)
    def test_search_min_score_filters(self):
        self.assertEqual(make().search("quantum banana",min_score=0.99),[])
    def test_search_scores_sorted(self):
        s=[r.score for r in make().search("gpu memory weather")]; self.assertEqual(s,sorted(s,reverse=True))
    def test_duplicate_doc_rejected(self):
        i=make()
        with self.assertRaises(ValueError): i.add("gpu","again")
    def test_replace_doc(self):
        i=make(); i.add("gpu","brand new text",replace=True); self.assertEqual(len(i),3)
    def test_remove_doc(self):
        i=make(); i.remove("gpu"); self.assertEqual(len(i),2)
        with self.assertRaises(KeyError): i.remove("gpu")
    def test_empty_doc_rejected(self):
        with self.assertRaises(ValueError): VectorIndex().add("x","   ")
    def test_chunking_overlap(self):
        chunks=chunk_text(" ".join(str(n) for n in range(100)),max_words=40,overlap_words=8)
        self.assertGreater(len(chunks),2); self.assertTrue(all(len(c.split())<=40 for c in chunks))
    def test_chunking_validation(self):
        with self.assertRaises(ValueError): chunk_text("a b",max_words=4,overlap_words=4)
        self.assertEqual(chunk_text(""),[])
    def test_build_context_cites(self):
        ctx=build_context(make().search("gpu memory",top_k=1)); self.assertTrue(ctx.startswith("[gpu]"))
    def test_bad_top_k(self):
        with self.assertRaises(ValueError): make().search("gpu",top_k=0)
if __name__=="__main__": unittest.main()
