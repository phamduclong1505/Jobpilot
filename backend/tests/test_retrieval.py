import sys
from pathlib import Path

from app.rag.bm25 import BM25, tokenize
from app.rag.chunking import chunk_job, requirements_of, split_sections
from app.rag.fusion import rrf
from app.rag.retriever import RetrievalConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import metrics as M  # noqa: E402


def test_tokenize_keeps_tech_tokens():
    toks = tokenize("Experience with C++, C#, Node.js and k8s; APIs")
    assert {"c++", "c#", "node.js", "kubernetes", "api"} <= set(toks)
    assert "with" not in toks


def test_bm25_ranks_matching_doc_first():
    bm = BM25(["python django postgres", "react typescript frontend", "python flask"])
    ranked = [i for i, _ in bm.search("django python")]
    assert ranked[0] == 0 and 1 not in ranked


def test_bm25_idf_rare_term_wins():
    bm = BM25(["python python python", "python rust", "python java"])
    assert bm.search("rust python")[0][0] == 1


def test_rrf_combines_rankings():
    fused = [d for d, _ in rrf([["a", "b", "c"], ["b", "c", "a"]])]
    assert fused[0] == "b"  # hang 2 + hang 1 > hang 1 + hang 3


def test_section_detection():
    secs = dict((ln, s) for s, ln in split_sections("Requirements\n- 3+ years Go\nBenefits:\n- Remote"))
    assert secs["3+ years Go"] == "requirements" and secs["Remote"] == "benefits"
    assert requirements_of("What you'll need: Python and SQL\nWe offer\n- Free lunch")[0] == (
        "requirements", "Python and SQL")


def test_contextual_chunk_prefix():
    chunks = chunk_job("ML Engineer", "Acme", "Requirements\n- Strong PyTorch skills for vision models")
    req = [c for c in chunks if c.section == "requirements"][0]
    assert req.ctx.startswith("ML Engineer @ Acme | requirements:")


def test_metrics():
    rel = {"a": 2, "b": 1}
    assert M.recall_at_k(["x", "a", "b"], rel, 2) == 0.5
    assert M.mrr(["x", "a"], rel) == 0.5
    assert M.ndcg_at_k(["a", "b"], rel, 2) == 1.0
    assert M.ndcg_at_k(["b", "a"], rel, 2) < 1.0
    assert M.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0


def test_hybrid_retrieval_on_fixtures(fixture_index):
    hits = fixture_index.search("golang microservices grpc", RetrievalConfig(k=5))["hits"]
    assert hits[0]["job_id"] == "f13"


def test_metadata_filter(fixture_index):
    hits = fixture_index.search("frontend vue react", RetrievalConfig(k=10, filters={"remote": True}))["hits"]
    ids = [h["job_id"] for h in hits]
    assert "f06" in ids and "f07" not in ids  # f07 onsite Amsterdam


def test_bm25_only_mode(fixture_index):
    res = fixture_index.search("laravel php", RetrievalConfig(mode="bm25", k=3))
    assert res["hits"][0]["job_id"] == "f25" and res["debug"]["n_rankings"] == 1
