# Results

Per-question outputs, aggregate metrics and paired comparisons from which the tables of
the manuscript were computed. File paths of the original runs are kept inside the files,
with the home folder written as `~`.

| Folder | Manuscript sections | Tables and figures |
|---|---|---|
| `final_planner/` | 5.2.1–5.2.3, 5.4, 5.6, 5.8, 5.10 | Tables 5–11, 14, 17, 20–23; Figures 3–4 |
| `braced_published_lists/` | 5.2.3 | Table 12, Figure 5 |
| `earlier_planners/` | 5.3, 5.4 | Tables 13–15 |
| `operations/` | 5.5 | Table 16 |
| `freebase/` | 5.7 | Tables 18–19 |
| `seeds/` | 5.9 | variance across three training seeds of the final planner |

## Files

- **`runs/<system>_<setting>_test/<test sets>/records_test.json.gz`**: a JSON list with
  one record per test question: the question, the gold answers, the gold and predicted
  depth, the sub-queries, the parsed hops, the seeds, the layer sizes, and the ranked
  candidates with their scores. Record `id`s match the `id`s in `data/` and in the public
  test sets.
- **`metrics_test.json`**: aggregate metrics per test set and cut-off rule, with the
  configuration of the run.
- **`compare/*.json`**: paired bootstrap comparisons (10,000 resamples) reported in the
  manuscript.
- **`final_planner/cutoff_models/`**: the fitted cut-off models (`kmodel.json`) and their
  per-question decisions on the training and development lists, one each for
  relation-cue, type-only and learned-scorer execution.
- **`final_planner/relation_scorer/fit_info.json`**: training summary of the learned
  relation scorer.
- **`final_planner/grpo/`**: the GRPO stage: the rewards of the sampled groups
  (`groups.jsonl`) and the run summaries.
- **`braced_published_lists/cutoff_rules/`**: cut-off rules fitted and applied on the
  published candidate lists of BRACED (Mach. Learn. Knowl. Extr. 2026, 8, 317).
- **`freebase/fb_webqsp`, `freebase/fb_cwq`**: per-question records
  (`records_<scorer>_<split>.jsonl.gz`, one JSON object per line) and metrics for each
  source of depth and each relation scorer.
- **`seeds/`, `earlier_planners/`**: aggregate metrics and paired comparisons.

```python
import gzip, json
records = json.load(gzip.open("results/final_planner/runs/s3_cue_test/"
                              "biohopr+biohopr_multi+biohopr3+biohopr_para+biohopr3_para/records_test.json.gz"))
```

## Names used in `runs/`

**Systems**

- `s3`: the ADEPT planner
- `grpo`: the ADEPT planner after the GRPO stage
- `braced`: the BRACED planner, executed by ADEPT
- `braced_records`: BRACED as published (its own plans, type-only hops, K = 25)
- `zeroshot`: the prompted backbone with worked examples
- `template`, `lookup`, `classifier`: the template baselines
- `oracle`: the gold plan

**Execution settings**

- `cue`: hops restricted by the relation-cue lexicon
- `learned`: hops restricted by the learned relation scorer
- `off`: type-only hops
