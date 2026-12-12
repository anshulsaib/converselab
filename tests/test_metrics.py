from evaluation.metrics import cer, corpus_wer, latency_summary, recall_at_k, reciprocal_rank, wer


def test_wer_substitution_and_insertion():
    # 5 reference words, 1 substitution + 1 insertion -> 2/5
    assert wer("i can not sleep well", "i can not sleep very bad") == 0.4


def test_wer_normalisation_ignores_case_punctuation_nukta_and_danda():
    assert wer("Hello, World!", "hello world") == 0.0
    assert wer("मुझे ज़्यादा नींद आती है।", "मुझे ज्यादा नींद आती है") == 0.0


def test_cer_and_corpus_wer():
    assert cer("abcd", "abxd") == 0.25
    # corpus WER = total errors / total words, not the mean of sentence WERs
    assert corpus_wer([("a b c d", "a b c d"), ("x", "y")]) == 1 / 5


def test_retrieval_metrics():
    assert recall_at_k(["a", "b", "c"], {"c"}, 1) == 0.0
    assert recall_at_k(["a", "b", "c"], {"c"}, 3) == 1.0
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == 0.5


def test_latency_summary():
    s = latency_summary([10, 20, 30, 40, 1000])
    assert s["p50"] == 30 and s["max"] == 1000
