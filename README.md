# ADEPT

Adaptive-Depth Execution of Planned Traversals for multi-hop question answering
over knowledge graphs.

Code, generated question sets and per-question results supporting the manuscript
*ADEPT: Adaptive Retrieval with Planned Traversals for Multi-Hop Question Answering
over Knowledge Graphs*, submitted to *Machine Learning and Knowledge Extraction*.

## What this is

ADEPT decides, for each question, how many hops to take, which relation each hop
follows and how many answers to return, while every returned entity stays traceable
to a path in the graph.

- A planner, Qwen2.5-7B-Instruct with a LoRA adapter, writes one to three
  sub-queries in a single call.
- A deterministic executor turns each sub-query into a typed, relation-restricted
  hop and ranks the reached entities by the number of distinct paths that reach them.
- A logistic cut-off model returns the prefix of that ranking with the highest
  expected F1.

ADEPT extends [BRACED](https://github.com/Warodom23/BRACED) and reuses its graph,
entity matcher and typed traversal.

On two-hop BioHopR questions ADEPT reaches macro-F1 0.967, against 0.638 for BRACED,
and keeps 0.904–1.000 on paraphrased biomedical questions, where a template
classifier falls to 0.013–0.185. The learned cut-off raises micro-F1 on BRACED's
published candidate lists from 0.424 to 0.671. On Freebase, a conjunction step lifts
macro-F1 on ComplexWebQuestions from 0.302 to 0.452.

## Layout

| Path | Contents |
|---|---|
| `src/adaptive/study3.py` | driver that runs every stage in order; each stage is skipped when its outputs exist |
| `src/adaptive/planner.py`, `targets.py` | planner training (LoRA SFT on executable plan targets) and batched plan generation |
| `src/adaptive/plan.py`, `program.py` | from the planner's text to an executable plan: seeds, hops, operation steps |
| `src/adaptive/executor.py`, `graph.py`, `make_graph.py` | typed h-hop execution with path-count votes on a typed graph |
| `src/adaptive/kselect.py` | learned cut-off model |
| `src/adaptive/relscore.py` | learned relation scorer |
| `src/adaptive/baselines.py` | template, lookup and classifier planners |
| `src/adaptive/run_adaptive.py`, `compare.py`, `error_analysis.py`, `latency.py` | evaluation, paired bootstrap comparisons, error analysis, latency |
| `src/adaptive/datasets.py`, `opsgen.py`, `paraphrase.py` | question sets: BioHopR, MetaQA, the generated three-hop and operation sets, paraphrases |
| `src/adaptive/fbdata.py`, `fbqa.py` | WebQSP and ComplexWebQuestions over Freebase |
| `src/adaptive/grpo.py` | reinforcement-learning stage (GRPO, outcome reward) on top of the fine-tuned planner |
| `src/common/` | BRACED environment loader, BioHopR loader, metrics and bootstrap, reports |
| `src/kcut/k_sweep.py` | per-question cut-off labels on candidate lists |
| `src/lab/labcfg.py` | reader of the run configuration |
| `src/braced/primekg_dedup.py` | BRACED's deduplicated PrimeKG access, imported by the BRACED notebook |
| `src/tests/` | self-tests on small synthetic graphs |
| `configs/lab_config.example.json` | template of the run configuration |
| `data/` | question sets generated for this study and the planner's training targets; see `data/README.md` |
| `results/` | per-question outputs, metrics and paired comparisons behind the reported tables; see `results/README.md` |

## Requirements

- Graph construction, execution, cut-off fitting and evaluation run on CPU with
  Python 3.8 or later, `numpy`, `pandas`, `matplotlib`, `scipy` and `pyahocorasick`.
- Planner training, plan generation, paraphrasing and the GRPO stage need one GPU.
  The reported runs used one NVIDIA H100 NVL (94 GB), CUDA 12.9, Python 3.12,
  PyTorch 2.13, Transformers 5.14, PEFT 0.19 and bitsandbytes 0.50.
- The Freebase stage downloads data from Hugging Face with `huggingface_hub` and reads
  it with `pyarrow`.

```bash
pip install -r requirements.txt
cd src && python3 tests/test_adaptive.py     # about 10 s on CPU; ends with ALL ADAPTIVE TESTS PASSED
```

## Inputs

Public resources, not redistributed here:

- **PrimeKG** v2: https://doi.org/10.7910/DVN/IXA7BM
- **BioHopR**: https://huggingface.co/datasets/knowlab-research/BioHopR
- **MetaQA** (`kb.txt`, vanilla 1-, 2- and 3-hop, NTM): https://github.com/yuyuz/MetaQA
- **WebQSP** and **ComplexWebQuestions** with the subgraphs released with Reasoning on
  Graphs: `rmanluo/RoG-webqsp` and `rmanluo/RoG-cwq` on Hugging Face, downloaded by
  `study3.py fbdata`
- **Qwen2.5-7B-Instruct**: `Qwen/Qwen2.5-7B-Instruct` on Hugging Face

From BRACED:

- the training notebook `src/training.ipynb` of https://github.com/Warodom23/BRACED.
  `src/common/braced_env.py` executes its cells, so the graph, entity matcher, split
  and typed traversal are those of BRACED.
- BRACED's preprocessed PrimeKG files (`entity_lookups.pkl`, `relation_index.pkl`) and
  its BioHopR split (`biohopr_splits.pkl`: 6,669 / 200 / 764 two-hop questions). They are
  derived from PrimeKG and BioHopR and are about 150 MB in total, so they are not stored
  in this repository; they are available from the corresponding authors.
- BRACED's adapter, only to run BRACED as a compared system.

Copy `configs/lab_config.example.json` to `configs/lab_config.json` and set the paths.
Relative paths are read relative to the configuration file.

## Running

All commands run from `src/`. Add `--plan` to any `study3.py` command to list its steps
without running them; `--force` redoes steps whose outputs exist.

```bash
C=../configs/lab_config.json

# Final planner: BioHopR, the generated three-hop set and MetaQA, trained with paraphrases
python3 adaptive/study3.py --config $C --out ../outputs/final --para-train --joint prepare --metaqa-root /path/to/MetaQA
python3 adaptive/study3.py --config $C --out ../outputs/final --para-train --joint --patience 0 --dev-n 0 all

# Two more training seeds of the final planner
python3 adaptive/study3.py --config $C --out ../outputs/final_s1 --para-train --joint --patience 0 --dev-n 0 --seed 1 all
python3 adaptive/study3.py --config $C --out ../outputs/final_s2 --para-train --joint --patience 0 --dev-n 0 --seed 2 all

# Learned relation scorer, then the GRPO stage on top of the final planner
python3 adaptive/study3.py --config $C --out ../outputs/final --para-train --joint relscore
python3 adaptive/study3.py --config $C --out ../outputs/final --para-train --joint grpo

# Plans with operations (conjunction, difference, union, comparison, superlative, count, verification)
python3 adaptive/study3.py --config $C --out ../outputs/ops --para-train --joint --ops --patience 0 --dev-n 1600 --eval-every 250 all

# Freebase: WebQSP and ComplexWebQuestions
python3 adaptive/study3.py --config $C --out ../outputs/fb fbdata --fb-src /path/to/rog
python3 adaptive/study3.py --config $C --out ../outputs/fb fbpilot --fb-base ../outputs/final
python3 adaptive/study3.py --config $C --out ../outputs/fb fbplan --fb-base ../outputs/final --patience 0 --dev-n 400

# Latency of a single request (200 test questions)
python3 adaptive/latency.py --config $C --run ../outputs/final --n 200 --out ../outputs/latency.json
```

Each run folder holds `data/`, `planner/`, `plans/`, `runs/<system>_<setting>_<split>/`,
`kmodel_*/`, `compare/`, `logs/` and a summary `STUDY3_RESULTS.md`. The question sets in `data/` of this
repository are the ones used in the paper; copying them into a run folder's `data/`
before `prepare` reuses them instead of generating them again.

## Where each result comes from

| Folder in `results/` | Manuscript sections | Tables and figures |
|---|---|---|
| `final_planner/` | 5.2.1–5.2.3, 5.4, 5.6, 5.8, 5.10 | Tables 5–11, 14, 17, 20–23; Figures 3–4 |
| `braced_published_lists/` | 5.2.3 | Table 12, Figure 5 |
| `earlier_planners/` | 5.3, 5.4 | Tables 13–15 |
| `operations/` | 5.5 | Table 16 |
| `freebase/` | 5.7 | Tables 18–19 |
| `seeds/` | 5.9 | variance across three training seeds of the final planner |

`results/README.md` describes the files and the names of the systems and settings.

## Not included

- The trained LoRA adapters of the planners. They can be retrained with the commands
  above and are available from the corresponding authors.
- The public datasets and BRACED's preprocessed files listed under Inputs.

## Citation

```bibtex
@article{phungjununt2026adept,
  title   = {{ADEPT}: Adaptive Retrieval with Planned Traversals for Multi-Hop
             Question Answering over Knowledge Graphs},
  author  = {Phungjununt, Warodom and Srisomboon, Kanabadee and Lee, Wilaiporn and
             Prayote, Akara and Pipanmekaporn, Luepol},
  journal = {Machine Learning and Knowledge Extraction},
  year    = {2026},
  note    = {Submitted}
}
```

## License

Code: Apache-2.0 (see `LICENSE`). The question sets in `data/` are derived from
PrimeKG, BioHopR and MetaQA, whose own licences also apply. Qwen2.5 is released under
Apache-2.0.

## Acknowledgements

This research budget was allocated by National Science, Research and Innovation Fund
(NSRF), and King Mongkut's University of Technology North Bangkok (Project no.
KMUTNB-FF-70-B-51).
