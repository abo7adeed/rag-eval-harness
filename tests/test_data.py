import json

from rag_eval.data import corpus_stats, load_squad

FIXTURE = {
    "data": [
        {
            "title": "Alpha",
            "paragraphs": [
                {
                    "context": "Alpha was founded in 1892.  It grew quickly.",
                    "qas": [
                        {
                            "id": "q1",
                            "question": "When was Alpha founded?",
                            "answers": [{"text": "1892", "answer_start": 17}],
                        },
                        {
                            "id": "q2",
                            "question": "When did Alpha start?",
                            "answers": [{"text": "1892", "answer_start": 17}],
                        },
                    ],
                },
                {
                    "context": "Alpha has two campuses.",
                    "qas": [
                        {
                            "id": "q3",
                            "question": "How many campuses?",
                            "answers": [{"text": "two", "answer_start": 14}],
                        }
                    ],
                },
            ],
        }
    ]
}


def _write(tmp_path):
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(FIXTURE), encoding="utf-8")
    return path


def test_load_squad_counts(tmp_path):
    paragraphs, queries = load_squad(_write(tmp_path))
    assert len(paragraphs) == 2
    assert len(queries) == 3


def test_load_squad_maps_questions_to_gold_paragraph(tmp_path):
    paragraphs, queries = load_squad(_write(tmp_path))
    by_id = {q.query_id: q for q in queries}
    assert by_id["q3"].gold_doc_id == [p.doc_id for p in paragraphs if "campuses" in p.text][0]


def test_load_squad_collapses_whitespace(tmp_path):
    paragraphs, _ = load_squad(_write(tmp_path))
    assert "  " not in paragraphs[0].text


def test_load_squad_deduplicates_paragraphs(tmp_path):
    payload = json.loads(json.dumps(FIXTURE))
    payload["data"][0]["paragraphs"].append(payload["data"][0]["paragraphs"][0])
    path = tmp_path / "dup.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    paragraphs, queries = load_squad(path)
    assert len(paragraphs) == 2
    assert len(queries) == 5


def test_corpus_stats_shape(tmp_path):
    paragraphs, queries = load_squad(_write(tmp_path))
    stats = corpus_stats(paragraphs, queries)
    assert stats["paragraphs"] == 2 and stats["queries"] == 3
    assert stats["words"] > 0
