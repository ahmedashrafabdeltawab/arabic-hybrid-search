from hybrid_search.evaluate import cross_fitted_fusion


def test_weight_for_each_fold_comes_from_the_other_fold():
    bm25, dense = [[1]] * 4, [[2]] * 4
    # Even queries want the dense document first, odd queries the BM25 one.
    wanted = {0: 2, 1: 1, 2: 2, 3: 1}
    fused, chosen = cross_fitted_fusion(
        bm25, dense, lambda i, ranking: float(ranking[0] == wanted[i])
    )
    assert chosen[0] > 0.5 and chosen[1] == 0.5
    # So even queries get the weight chosen on odd ones (0.5), and vice versa.
    assert [r[0] for r in fused] == [1, 2, 1, 2]
