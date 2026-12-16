from rag_eval.reader import extract_answer, question_type
from rag_eval.rerank import SentenceReranker, split_sentences

PARAGRAPH = (
    "The university was founded in 1892 by a group of local farmers. "
    "It grew slowly until the 1950s, when the state took over its funding."
)


def test_split_sentences_two_sentences():
    assert len(split_sentences(PARAGRAPH)) == 2


def test_question_type_date():
    assert question_type("In what year was it founded?") == "date"


def test_question_type_number():
    assert question_type("How many students enrolled?") == "number"


def test_question_type_person():
    assert question_type("Who founded the university?") == "person"


def test_reader_returns_year_for_date_question():
    answer = extract_answer("In what year was the university founded?", PARAGRAPH)
    assert "1892" in answer


def test_reader_answer_is_inside_the_paragraph():
    answer = extract_answer("Who founded the university?", PARAGRAPH)
    assert answer and answer.strip(".") in PARAGRAPH


def test_reader_handles_empty_paragraph():
    assert extract_answer("Who founded it?", "") == ""


def test_reranker_prefers_paragraph_with_matching_sentence():
    idf = {"afc": 3.0, "denver": 3.0, "broncos": 3.0, "weather": 2.0}
    reranker = SentenceReranker(idf)
    relevant = "The AFC champion Denver Broncos won the game."
    irrelevant = "The weather that day was cold and windy."
    assert reranker.score("Who won the AFC game?", relevant) > reranker.score(
        "Who won the AFC game?", irrelevant
    )


def test_reranker_returns_all_candidates():
    idf = {"a": 1.0}
    reranker = SentenceReranker(idf)
    candidates = [(0, 2.0), (1, 1.0)]
    assert len(reranker.rerank("a", candidates, ["a b", "b c"])) == 2


def test_reranker_rejects_empty_idf():
    try:
        SentenceReranker({})
    except ValueError:
        return
    raise AssertionError("expected ValueError")
