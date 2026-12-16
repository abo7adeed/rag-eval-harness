# rag-eval-harness

A retrieval and answer evaluation harness for RAG pipelines, with measured baselines on SQuAD dev.
No API keys, no model downloads: the whole run is offline once the 4.8 MB dataset is in the repo.

The point of the repo is the measurement, not a leaderboard entry. Every number below comes from
`results/metrics.json`, which the code writes; nothing is typed in by hand.

## What it measures

Given a corpus of passages and a set of questions with known answers, the harness scores:

- **Retrieval**: recall@1/5/10/20, MRR@10, nDCG@10, each with a 95% bootstrap confidence interval.
- **Answerability**: answer-in-context@1 and @5, the share of questions whose gold answer string
  actually appears in the retrieved passage. This is the cheapest check that a retriever is good
  enough for a generator to succeed.
- **Answer quality**: exact match and token F1 from a pluggable reader, plus an oracle run that
  hands the reader the gold passage so retrieval error and reader error can be separated.
- **Differences between configurations**: paired bootstrap p-values, so a 0.4 point gap is not
  reported as a win.

## Data

SQuAD v1.1 dev set (Rajpurkar et al., 2016), CC BY-SA 4.0, committed at `data/raw/dev-v1.1.json`:

| | |
| --- | --- |
| articles | 48 |
| unique paragraphs (the retrieval corpus) | 2,067 |
| questions | 10,570 |
| questions with more than one gold answer | 5,625 |
| words in the corpus | 253,780 |
| mean paragraph length | 122.8 words |

Paragraphs repeat across questions, so the corpus is deduplicated by paragraph text. A question
whose gold paragraph is missing from the corpus is dropped rather than scored as a miss.

## Results (10,570 questions, full corpus)

Retrieval, per configuration:

| configuration | R@1 | R@5 | R@10 | R@20 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25, stemmed | **0.763** | **0.919** | **0.944** | **0.965** | **0.829** | **0.858** |
| BM25, no stemming | 0.748 | 0.904 | 0.934 | 0.957 | 0.816 | 0.845 |
| TF-IDF cosine | 0.714 | 0.899 | 0.937 | 0.963 | 0.794 | 0.829 |
| BM25 + sentence rerank | 0.763 | 0.913 | 0.943 | 0.965 | 0.828 | 0.856 |

Answers, per configuration. Ans@k is the share of questions whose gold answer string is inside
the retrieved passage; EM and F1 compare the reader's answer to the gold answers:

| configuration | Ans@1 | Ans@5 | EM | F1 |
| --- | --- | --- | --- | --- |
| BM25, stemmed | **0.787** | **0.924** | 0.123 | 0.234 |
| BM25, no stemming | 0.772 | 0.913 | 0.121 | 0.227 |
| TF-IDF cosine | 0.738 | 0.908 | 0.111 | 0.215 |
| BM25 + sentence rerank | 0.783 | 0.919 | 0.127 | **0.240** |
| reader alone, gold paragraph (2,000 questions) | | | 0.143 | 0.257 |

95% confidence intervals for recall@1: BM25 [0.755, 0.771], no stemming [0.739, 0.756],
TF-IDF [0.705, 0.723], BM25 + rerank [0.755, 0.771].

Paired bootstrap on recall@1 (500 resamples):

| comparison | delta | p |
| --- | --- | --- |
| BM25 + rerank vs BM25 | +0.0001 | 1.00 |
| BM25 vs TF-IDF | +0.0489 | < 0.002 |
| BM25 vs BM25 without stemming | +0.0152 | < 0.002 |

![Recall at k](results/figures/recall-at-k.png)

![Answer F1, end to end versus reader alone](results/figures/answer-f1.png)

### What the numbers say

1. **Retrieval stops being the bottleneck long before the answer does.** Recall@20 is 96.5% and
   recall@1 is 76.3%, but end-to-end answer F1 is 0.234 against 0.257 when the reader is handed the
   gold paragraph. Most of the lost score is the reader, not the retriever. A report that quotes
   only recall would have hidden that, which is the reason the oracle run exists.
2. **The sentence reranker is not worth shipping here.** It moves recall@1 by +0.0001 with p = 1.00
   and F1 by +0.006. On short, self-contained paragraphs a second lexical stage mostly repeats what
   BM25 already did. It stays in the repo as a configuration you can measure, not as a recommendation.
3. **Preprocessing choices are worth measuring.** Light stemming buys 1.5 points of recall@1 over no
   stemming (p < 0.002), and BM25 beats TF-IDF cosine by 4.9 points (p < 0.002). Both are cheap
   decisions that a pipeline owner makes once and rarely re-checks.

## Limits of this evaluation

- SQuAD paragraphs are short, self-contained English Wikipedia passages. Enterprise retrieval, where
  an answer spans several chunks and the corpus is 10^5 to 10^7 documents, is harder than this.
- SQuAD questions were written by annotators looking at the paragraph, so they share vocabulary with
  it. Real user questions do not, and lexical recall will be lower on them.
- One gold paragraph per question. A question that is also answered in another paragraph is scored
  as a miss.
- The reader is a lexical extractor, deliberately. F1 0.234 measures a floor, not the harness's
  ceiling: swap in a real generator and the same queries, the same metrics and the same confidence
  intervals apply. Treat the answer numbers as a comparison between readers, not as a claim about
  RAG quality in general.
- No embeddings and no cross-encoder. That keeps the repo runnable with no keys, no GPU and no model
  download, and it is why the baselines are naive ones.

## Reproduce

```bash
python -m pip install -e .           # installs numpy and matplotlib, puts rag_eval on the path
python -m rag_eval.cli download      # only if data/raw/dev-v1.1.json is missing
python -m rag_eval.cli evaluate      # about 60 s on one CPU core, writes results/
python -m pytest -q                  # 58 tests
```

`python -m rag_eval.cli evaluate --limit 500` runs a quick subset. `--no-download` fails instead of
fetching the data, which is what CI should use.

## Layout

```
src/rag_eval/
  data.py       SQuAD loading, paragraph deduplication, corpus statistics
  text.py       normalisation, tokenisation, light stemming
  bm25.py       Okapi BM25 with an inverted index
  tfidf.py      TF-IDF cosine with sparse postings
  rerank.py     sentence-overlap second stage
  reader.py     lexical extractive reader (the pluggable answer stage)
  metrics.py    recall, MRR, nDCG, EM, F1, bootstrap intervals, paired bootstrap
  evaluate.py   configurations, oracle run, result payload
  figures.py    the two charts above
  cli.py        download and evaluate entry points
tests/          58 pytest tests
results/        metrics.json and the figures
```

## Plugging in a real generator

`reader.extract_answer(question, paragraph, term_idf)` is the only function the answer metrics call.
Any object with the same signature works, for example a call to an LLM with a short prompt and a
strict "answer with a span from the passage or say unanswerable" instruction. Keep the returned
string as the answer and the existing EM, F1 and oracle comparison apply unchanged.

## Licence

Code: MIT. Data: SQuAD v1.1, CC BY-SA 4.0, (c) Stanford University. See `LICENSE`.
