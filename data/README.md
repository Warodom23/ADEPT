# Data

The question sets generated for this study and the training targets of the planner.
The public datasets (PrimeKG, BioHopR, MetaQA, WebQSP and ComplexWebQuestions) are not
redistributed here; the top-level README lists their sources.

## Generated question sets

| Folder | Train | Dev | Test | Content | Test questions by number of hops |
|---|---|---|---|---|---|
| `biohopr3` | 3,730 | 523 | 1,068 | questions over PrimeKG with one to three hops in BioHopR's phrasing (BioHopR-3) | 1: 192, 2: 438, 3: 438 |
| `biohopr_para` | 1,782 | 230 | 990 | paraphrased BioHopR questions | 1: 358, 2: 632 |
| `biohopr3_para` | 1,940 | 399 | 818 | paraphrased BioHopR-3 questions | 1: 175, 2: 364, 3: 279 |
| `bio_ops` | 9,542 | 1,370 | 2,688 | PrimeKG questions with branches and operations | 1: 1067, 2: 1273, 3: 348 |
| `bio_ops_para` | 1,509 | 205 | 1,670 | paraphrased PrimeKG operation questions | 1: 768, 2: 755, 3: 147 |
| `metaqa_ops` | 9,732 | 1,223 | 2,645 | MetaQA questions with branches and operations | 1: 1175, 2: 1128, 3: 342 |
| `metaqa_ops_para` | 248 | 42 | 340 | paraphrased MetaQA operation questions | 1: 243, 2: 90, 3: 7 |

Each line of `train.jsonl`, `dev.jsonl` and `test.jsonl` is one question with its `id`,
the question text, the topic entity (`source`, `source_type`), the gold answers (`gold`),
the depth and the gold relation path (`sig`, `chain`). Items of the operation sets also
carry the question type (`qtype`: bridge, conjunction, difference, union, comparative,
superlative, count or verify), the kind of answer and the gold `program` of hops and
operations. Record `id`s match the `id`s in `results/`.

**How the sets were built**

- `biohopr3`: `src/adaptive/datasets.py biohopr3` on BRACED's typed PrimeKG graph,
  seed 0, split 70/10/20. `build_info.json` gives the counts per split and depth and the
  candidates that were rejected.
- `bio_ops`, `metaqa_ops`: `src/adaptive/opsgen.py --kind primekg` and `--kind metaqa`,
  seed 0, split 70/10/20, with `build_info.json` as above.
- Paraphrased sets: `src/adaptive/paraphrase.py`. Each question was reworded by the
  backbone, Qwen2.5-7B-Instruct without an adapter, keeping the entity name verbatim. A
  paraphrase was kept only when it still contained the entity exactly, still named the
  answer type, differed from the original and had 5 to 60 words; for the operation sets,
  also when the operation, its direction and any number were unchanged. Gold answers and
  paths are those of the original question. `build_info_<split>.json` gives the numbers
  kept and rejected, and `spot_check_<split>.md` lists 60 original–paraphrase pairs for
  reading.

## Training targets of the planner

| Folder | Train | Dev | Content |
|---|---|---|---|
| `sft/final_planner` | 18,427 | 1,657 | targets of the final planner |
| `sft/operations_planner` | 36,184 | 4,254 | targets of the planner with operation steps |

Each line pairs a question with its target, a JSON list of sub-queries that was kept
only when the plan parser recovers the gold path from it, so that every target executes
(`src/adaptive/targets.py`). `sft_info.json` gives the
system prompt and how many questions of each set and depth were used. The targets
include questions from the training splits of BioHopR and MetaQA.

## Licences

The sets are derived from PrimeKG, BioHopR and MetaQA, whose own licences also apply.
