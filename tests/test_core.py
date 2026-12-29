import math
import random

import pytest

from hybrid_search.data import parse_qrels, reservoir_sample
from hybrid_search.fusion import reciprocal_rank_fusion
from hybrid_search.metrics import bootstrap_ci, mrr_at_k, ndcg_at_k, recall_at_k
from hybrid_search.text import light_stem, normalize, tokenize_arabic, tokenize_raw


def test_normalize_unifies_spelling_variants():
    assert normalize("مُحَمَّد") == "محمد"
    assert normalize("أحمد إلى آخر") == "احمد الي اخر"
    assert normalize("مـــصر ٢٠٢٦") == "مصر 2026"


@pytest.mark.parametrize(
    "a, b", [("المدرسة", "مدرسه"), ("القاهرة", "القاهره"), ("الأهرام", "الاهرام")]
)
def test_arabic_tokenizer_matches_variants_the_raw_one_misses(a, b):
    assert tokenize_raw(a) != tokenize_raw(b)
    assert tokenize_arabic(a) == tokenize_arabic(b)


def test_light_stem_strips_affixes_but_keeps_short_words():
    assert light_stem("والكتاب") == light_stem("بالكتاب") == "كتاب"
    assert light_stem("وال") == "وال"
    assert light_stem("ال") == "ال"


def test_tokenizer_drops_punctuation_and_handles_empty_text():
    assert tokenize_raw("ما هي، مصر؟") == ["ما", "هي", "مصر"]
    assert tokenize_arabic("؟!") == []


def test_rrf_rewards_agreement_between_rankings():
    # Document 2 is second in both lists; 1 and 3 are first in only one list each.
    assert reciprocal_rank_fusion([[1, 2], [3, 2]])[0] == 2


def test_rrf_keeps_order_of_single_ranking_and_accepts_empty_ones():
    assert reciprocal_rank_fusion([[5, 1, 9], []]) == [5, 1, 9]
    assert reciprocal_rank_fusion([[], []]) == []


def test_rrf_weight_shifts_the_result_towards_the_heavier_ranking():
    assert reciprocal_rank_fusion([[1], [2]], weights=[0.2, 0.8]) == [2, 1]
    assert reciprocal_rank_fusion([[1], [2]], weights=[0.8, 0.2]) == [1, 2]


def test_metrics_on_hand_computed_example():
    ranked, relevant = ["a", "b", "c", "d"], {"b", "d"}
    assert recall_at_k(ranked, relevant, k=2) == 0.5
    assert mrr_at_k(ranked, relevant) == 0.5
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(ranked, relevant) == pytest.approx(expected)


def test_metrics_limits():
    assert ndcg_at_k(["a", "b"], {"a", "b"}) == pytest.approx(1)
    assert ndcg_at_k(["x"], {"a"}) == mrr_at_k([], {"a"}) == 0
    assert mrr_at_k(["x"] * 10 + ["a"], {"a"}, k=10) == 0


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    values = [0.0, 1.0] * 50
    low, high = bootstrap_ci(values, n_resamples=500)
    assert low < 0.5 < high
    assert (low, high) == bootstrap_ci(values, n_resamples=500)


def test_parse_qrels_keeps_negative_judgements():
    assert parse_qrels(["0\tQ0\t1#1\t1", "0\tQ0\t1#2\t0"]) == {"0": {"1#1": 1, "1#2": 0}}


def test_reservoir_sample_is_unique_and_roughly_uniform():
    rng = random.Random(0)
    counts = [0] * 10
    for _ in range(3000):
        sample = reservoir_sample(range(10), 3, rng)
        assert len(set(sample)) == 3
        for item in sample:
            counts[item] += 1
    assert all(780 < c < 1020 for c in counts)
