import sys
from pathlib import Path

from app.rag.bm25 import BM25, tokenize
from app.rag.chunking import chunk_job, split_sections
from app.rag.fusion import rrf
from app.rag.retriever import RetrievalConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from lib import metrics as M  # noqa: E402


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
    assert split_sections("What you'll need: Python and SQL\nWe offer\n- Free lunch")[0] == (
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


def test_hybrid_retrieval_on_fixtures(fixture_index):
    hits = fixture_index.search("golang microservices grpc", RetrievalConfig(k=5))["hits"]
    assert hits[0]["job_id"] == "f13"


def test_metadata_filter(fixture_index):
    hits = fixture_index.search("frontend vue react", RetrievalConfig(k=10, filters={"remote": True}))["hits"]
    ids = [h["job_id"] for h in hits]
    assert "f06" in ids and "f07" not in ids  # f07 onsite Amsterdam



# Gate chat luong truy hoi (chay trong CI): fixtures + embedding offline, fail neu duoi nguong.
QUALITY_GATES = {"recall@10": 0.95, "ndcg@10": 0.90}


def test_retrieval_quality_gate(fixture_index):
    import json
    root = Path(__file__).resolve().parents[2]
    with open(root / "eval" / "fixtures" / "queries.jsonl", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]
    scores = {m: [] for m in QUALITY_GATES}
    for q in queries:
        ranked = [h["job_id"] for h in fixture_index.search(q["query"], RetrievalConfig(k=10))["hits"]]
        scores["recall@10"].append(M.recall_at_k(ranked, q["relevant"]))
        scores["ndcg@10"].append(M.ndcg_at_k(ranked, q["relevant"]))
    means = {m: sum(v) / len(v) for m, v in scores.items()}
    failed = {m: round(means[m], 3) for m, thr in QUALITY_GATES.items() if means[m] < thr}
    assert not failed, f"duoi nguong {QUALITY_GATES}: {failed}"
