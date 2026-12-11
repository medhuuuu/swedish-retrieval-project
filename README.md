# Swedish Retrieval Project

Comparing sparse (BM25), dense (multilingual-E5), hybrid, and reranked retrieval on Swedish documents, with a focus on compound words, document length, and domain.

Course: LIS070 - Project Course in AI and Language, Stockholm University
Author: Tanjila Ahmed Medha (supervisor: Murathan Kurfalı)

Report: *Comparing Sparse, Dense, and Hybrid Retrieval with LLM Reranking for Swedish Documents: A Cross-Domain Study* (draft: [`docs/Medha_LIS070_report_draft.pdf`](docs/Medha_LIS070_report_draft.pdf), LaTeX source in [`report/`](report/)).

## Research questions

| | Question |
|---|---|
| RQ1 | Which retrieval method (BM25, dense, or hybrid) performs best for Swedish documents? |
| RQ2 | How does compound density affect retrieval, and can compound handling help? |
| RQ3 | How do domain and document length affect retrieval? |
| RQ4 | Does reranking improve retrieval quality, and what does it cost in latency? |

## Data

Both datasets are used through MTEB (not stored in this repository, see `data/` in `.gitignore`):

| | SweFAQ (`mteb/SweFaqRetrieval`) | Swedn (`mteb/SwednRetrieval`) |
|---|---|---|
| Domain | Swedish government FAQ | Dagens Nyheter news |
| Documents / queries | 511 / 513 | 6,141 / 3,072 |
| Relevant docs per query | 1 | 2 |
| Mean document length (words) | 52.5 | 348.6 |
| Evaluation | 5-fold cross-validation (n=513) | tuned on dev, reported on test (n=1,024) |

## Systems

- **BM25**: Okapi BM25 over lowercased word tokens (`\w+`). The tokenizer fix (whitespace-only to word characters) raised nDCG@10 from 0.396 to 0.522 (SweFAQ) and from 0.571 to 0.680 (Swedn, all queries).
- **Compound variants**: M1 decompounded BM25 (CompoundPiece; indexes the compound and its parts), M2 character 3-5-gram BM25 (best sparse system), M3 query expansion for dense retrieval (hurt dense, dropped).
- **Dense**: multilingual-E5 base and large (E5-large is final). Swedn documents are split into 400-word chunks (50 overlap), and a document is scored by its best chunk. BGE-M3, Qwen3-Embedding-0.6B, and an ensemble were also tested.
- **Hybrid\***: union of sparse top-100 and dense top-100, min-max normalised, fused as `alpha * dense + (1 - alpha) * sparse` (M2 + E5-large). Swedn: min-max fusion, alpha=0.5. SweFAQ: weighted RRF, k=60, alpha=0.95. Equal-weight RRF was worse than dense alone.
- **Reranking**: top candidates of Hybrid\* (pool 10/20/30) reranked by the cross-encoder `BAAI/bge-reranker-v2-m3` or by Qwen2.5-7B-Instruct (pointwise Yes/No). The reranker score is fused with the first-stage score (weight tuned on dev).

## Main results (nDCG@10)

Full tables with Recall@1/3/10: [`results/final_main_table.csv`](results/final_main_table.csv) and [`results/final_rerank_table.csv`](results/final_rerank_table.csv).

| System | SweFAQ | Swedn (test) |
|---|---:|---:|
| BM25 | 0.522 | 0.647 |
| BM25 + char n-gram (M2) | 0.642 | 0.713 |
| Dense (E5-base) | 0.753 | 0.738 |
| Equal-weight RRF (BM25 + E5-base) | 0.675 | 0.721 |
| Hybrid tuned (M2 + E5-base) | 0.762 | 0.794 |
| Dense (E5-large) | 0.799 | 0.782 |
| **Hybrid\*** (M2 + E5-large) | 0.805 | 0.823 |
| + BGE rerank (pool 20) | **0.813** | **0.843** |

The reranking row uses a separately tuned first stage (first-stage nDCG@10 0.803 on SweFAQ, 0.828 on Swedn).

![nDCG@10 per system](results/final_ladder.png)

### Reranking latency (seconds per query, pool 20, Kaggle NVIDIA T4 GPUs)

| Reranker | SweFAQ nDCG@10 | SweFAQ s/query | Swedn nDCG@10 | Swedn s/query |
|---|---:|---:|---:|---:|
| BGE cross-encoder (best chunk) | 0.813 | 0.59 | 0.843 | 1.05 |
| Qwen2.5-7B (best chunk) | 0.812 | 3.68 | 0.838 | 6.25 |

### Findings

1. **RQ1**: Dense clearly beats BM25 on both datasets. Tuned hybrid beats dense significantly only on Swedn (+0.042), not on SweFAQ (+0.006, not significant).
2. **RQ2**: Higher compound density does not lower performance. Compound handling helps BM25 but adds almost nothing once BM25 is fused with E5-large.
3. **RQ3**: Document length matters on SweFAQ (short answers are harder) and hardly on Swedn. The dense-over-BM25 gap is larger on SweFAQ.
4. **RQ4**: Reranking gives a small gain, significant on Swedn (+0.015) and not on SweFAQ (+0.010). BGE matches Qwen's quality at about one sixth of the latency.

Significance: paired bootstrap (2,000 resamples), Wilcoxon signed-rank, Holm correction (`results/step*_significance.csv`).

## Repository structure

```
notebooks/   numbered experiment notebooks (run in order, see below)
src/         helper code (BM25, compound splitting, utilities, report tables)
results/     result tables (CSV/LaTeX), figures, error-analysis examples
report/      LaTeX source of the report draft (main.tex, refs.bib, figures)
docs/        PDF of the report draft
```

### Notebooks

| Notebook | Content |
|---|---|
| `01_data_loading_and_exploration` | load SweFAQ and Swedn, corpus statistics |
| `02_bm25_baseline`, `06_bm25_tokenizer_fix` | BM25 baseline and the tokenizer fix |
| `03_dense_retrieval` | E5 dense retrieval |
| `04_hybrid_retrieval`, `07_hybrid_fixed`, `10_weighted_fusion` | hybrid fusion (equal RRF, tuned score fusion, weighted RRF) |
| `05_llm_reranking`, `05b_llm_reranking_pointwise` | first LLM reranking experiments (listwise and pointwise) |
| `08_compound_density`, `09_compound_methods` | compound density bins, M1/M2/M3 variants |
| `11_reranking` | reranking experiments (E5-base first stage) |
| `13_rerank_e5large` | final reranking (cross-encoder and Qwen) on the E5-large Hybrid\* ranking |
| `12_stronger_dense` | E5-large, BGE-M3, Qwen3-Embedding, ensemble |
| `14_length_and_error_analysis` | document-length bins and error analysis |

All notebooks were run on Kaggle (NVIDIA T4 GPUs). `src/make_report_tables.py` collects `results/*.csv` into the final report tables and the figure `results/final_ladder.png`.

### Results files

- `final_main_table.*`, `final_rerank_table.*`, `final_ladder.png`: tables and figure used in the report.
- `step6_*`, `step12_*`, `step13_*`, `step14_*`: per-step outputs (summaries, chosen parameters, significance tests, density and length bins, latency).
- `compound_*`: compound density per query, bins, regression, and splitter validation (150 manually labelled words; CompoundPiece precision 0.56, recall 0.91).
- `step14_error_examples.txt`, `step14_rerank_examples.txt`: qualitative error analysis.
- **Old results (before the BM25 tokenizer fix):** `all_retrieval_results.csv`, `bm25_results.csv`, `dense_results.csv`. They are kept only for the before/after comparison and are not used in the report.

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt` is a full environment freeze; many packages are only needed for Jupyter.

## Known limitations

- The first-stage alpha for SweFAQ was tuned on all 513 queries, which may make the SweFAQ hybrid results slightly optimistic.
- The compound splitter (CompoundPiece) has limited precision, so compound density is a noisy measure.
- Only two datasets and one dense model family (E5-large) in the final experiments. No downstream RAG evaluation.
- Latency was measured on one GPU type (Kaggle T4) and depends on hardware.

## AI use

I used Claude (Anthropic) during this project; the exact scope is described in the AI Use Statement in the report (Appendix A).