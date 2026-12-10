"""The README results and latency tables match results/v2/summary.json and latency.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text().replace("−", "-")
SUMMARY = json.loads((ROOT / "results/v2/summary.json").read_text())["bge-base"]
LATENCY = json.loads((ROOT / "results/v2/latency.json").read_text())

ROWS = [  # README row label -> (stage, config) in summary.json
    ("Query decomposition", "s08_query_rewriting", "decompose (v1 form)"),
    ("HyDE", "s08_query_rewriting", "hyde (v1 form)"),
    ("Step-back prompting", "s08_query_rewriting", "step_back (v1 form)"),
    ("Reranking on dense, bge-reranker-base", "s07_reranking", "dense -> bge-reranker-base (replace)"),
    ("BGE query instruction prefix", "s03_benchmark", "query format: alt"),
    ("Late interaction (ColBERT, full corpus)", "s10_late_interaction", "colbert (full corpus)"),
    ("Contextual retrieval (600-doc subset)", "s09_contextual", "contextualised (gemma4:12b blurbs)"),
    ("Multi-query (3 paraphrases + RRF)", "s08_query_rewriting", "multi_query (v1 form)"),
    ("Weighted hybrid 0.7/0.3", "s06_hybrid", "weighted 0.7/0.3"),
    ("**Reranking on dense, Qwen3-Reranker-4B**", "s07_reranking", "dense -> qwen3-reranker-4b (replace)"),
    ("Reranking on BM25, bge-reranker-base (vs BM25 alone)", "s07_reranking_vs_bm25",
     "bm25 -> bge-reranker-base (replace)"),
    ("**Reranking on BM25, Qwen3-Reranker-4B (vs BM25 alone)**", "s07_reranking_vs_bm25",
     "bm25 -> qwen3-reranker-4b (replace)"),
]


def _row(label):
    for line in README.splitlines():
        if line.startswith(f"| {label} |"):
            return line
    raise AssertionError(f"row not found: {label}")


def test_results_table_deltas_and_cis():
    for label, stage, config in ROWS:
        r = SUMMARY[stage]["rows"][config]
        lo, hi = r["ci95"]
        line = _row(label).replace("*", "")
        assert f"| {r['delta']:+.3f} |" in line, label
        assert f"[{lo:+.3f}, {hi:+.3f}]" in line, label


def test_reranker_cost_ratio():
    first = LATENCY["first_stage"]["query_embedding_ms"] + LATENCY["first_stage"]["dense_search_ms"]
    ratio = LATENCY["qwen3-reranker-4b"]["median_ms"] / first
    assert f"about {round(ratio, -1):.0f}x" in README
    assert f"{LATENCY['qwen3-reranker-4b']['median_ms']:,} ms" in README
