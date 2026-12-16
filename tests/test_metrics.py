import pytest

from rag_eval.metrics import (
    bootstrap_ci,
    contains_answer,
    exact_match,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap,
    recall_at_k,
    token_f1,
)


def test_recall_at_k_hit_inside_window():
    assert recall_at_k(["a", "b", "c"], {"b"}, 2) == 1.0


def test_recall_at_k_miss_outside_window():
    assert recall_at_k(["a", "b", "c"], {"c"}, 2) == 0.0


def test_mrr_first_position():
    assert mrr_at_k(["a", "b"], {"a"}, 10) == 1.0


def test_mrr_second_position():
    assert mrr_at_k(["a", "b"], {"b"}, 10) == pytest.approx(0.5)


def test_mrr_zero_past_cutoff():
    assert mrr_at_k(["a", "b"], {"b"}, 1) == 0.0


def test_ndcg_single_relevant_at_top():
    assert ndcg_at_k(["a"], {"a"}, 10) == pytest.approx(1.0)


def test_ndcg_decays_with_rank():
    assert ndcg_at_k(["x", "a"], {"a"}, 10) == pytest.approx(0.6309, abs=1e-3)


def test_exact_match_normalises_case_and_articles():
    assert exact_match("The Broncos", ["broncos"]) == 1.0


def test_exact_match_wrong_answer():
    assert exact_match("Panthers", ["broncos"]) == 0.0


def test_token_f1_partial_overlap():
    assert token_f1("Denver Broncos", ["Denver Broncos team"]) == pytest.approx(0.8)


def test_token_f1_no_overlap():
    assert token_f1("carolina", ["denver"]) == 0.0


def test_contains_answer_matches_token_span():
    assert contains_answer("The Denver Broncos won.", ["Denver Broncos"]) == 1.0


def test_contains_answer_rejects_substring_inside_word():
    assert contains_answer("Broncosville is a town.", ["Broncos"]) == 0.0


def test_bootstrap_ci_brackets_mean():
    low, high = bootstrap_ci([1.0, 0.0] * 100, iterations=500)
    assert low < 0.5 < high


def test_bootstrap_ci_constant_sample_is_degenerate():
    low, high = bootstrap_ci([0.7] * 50, iterations=200)
    assert low == pytest.approx(0.7) and high == pytest.approx(0.7)


def test_paired_bootstrap_identical_samples():
    values = [1.0, 0.0, 1.0, 1.0]
    assert paired_bootstrap(values, values, iterations=200) == 1.0


def test_paired_bootstrap_detects_large_difference():
    a = [1.0] * 50 + [0.0] * 50
    b = [0.0] * 100
    assert paired_bootstrap(a, b, iterations=500) < 0.01


def test_paired_bootstrap_requires_equal_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.0])
