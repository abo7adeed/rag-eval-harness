from rag_eval.data import Paragraph, Query
from rag_eval.evaluate import Config, evaluate_all, run_config, write_results

PARAGRAPHS = [
    Paragraph("p1", "Sport", "The Denver Broncos won Super Bowl 50 in 2016."),
    Paragraph("p2", "Weather", "Snow fell across the region during the winter."),
    Paragraph("p3", "Sport", "The Carolina Panthers lost the final game."),
]
QUERIES = [
    Query("q1", "Who won Super Bowl 50?", "p1", ("Denver Broncos",)),
    Query("q2", "Where did snow fall?", "p2", ("the region",)),
]
CONFIG = Config(name="bm25", retriever="bm25", description="test")


def test_run_config_ranks_gold_first():
    result = run_config(CONFIG, PARAGRAPHS, QUERIES)
    assert result.ranks[0] == 0


def test_run_config_scores_answers():
    result = run_config(CONFIG, PARAGRAPHS, QUERIES)
    assert len(result.answer_f1) == 2
    assert all(0.0 <= value <= 1.0 for value in result.answer_f1)


def test_run_config_reader_none_skips_answers():
    result = run_config(CONFIG, PARAGRAPHS, QUERIES, reader_on="none")
    assert result.answer_f1 == []


def test_metrics_keys_present():
    metrics = run_config(CONFIG, PARAGRAPHS, QUERIES).metrics()
    for key in ("recall@1", "recall@10", "mrr@10", "ndcg@10", "f1", "answer_in_context@1"):
        assert key in metrics


def test_evaluate_all_payload_shape():
    configs = [CONFIG, Config(name="tfidf", retriever="tfidf", description="test tfidf")]
    payload = evaluate_all(PARAGRAPHS, QUERIES, configs, oracle_sample=2)
    assert payload["corpus"]["queries"] == 2
    assert set(payload["configs"]) == {"bm25", "tfidf"}
    assert payload["oracle_reader"]["sample_size"] == 2
    assert payload["comparisons"][0]["a"] == "bm25"


def test_write_results_roundtrip(tmp_path):
    payload = evaluate_all(PARAGRAPHS, QUERIES, [CONFIG], oracle_sample=2)
    path = write_results(payload, tmp_path)
    assert path.exists() and path.read_text(encoding="utf-8").startswith("{")
