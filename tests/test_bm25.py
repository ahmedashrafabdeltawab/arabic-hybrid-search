from hybrid_search.retrievers import BM25Retriever
from hybrid_search.text import tokenize_arabic, tokenize_raw

DOCS = [
    "القاهرة هي عاصمة جمهورية مصر العربية",
    "كرة القدم لعبة شعبية",
    "يقع برج إيفل في باريس",
]


def test_finds_matching_document_first():
    assert BM25Retriever(DOCS, tokenize_arabic).search("عاصمة مصر", k=3)[0] == 0


def test_arabic_tokenizer_recovers_spelling_variant():
    query = "القاهره"
    assert BM25Retriever(DOCS, tokenize_raw).search(query, k=3) == []
    assert BM25Retriever(DOCS, tokenize_arabic).search(query, k=3) == [0]


def test_unknown_words_return_nothing():
    assert BM25Retriever(DOCS, tokenize_arabic).search("xyz", k=3) == []
