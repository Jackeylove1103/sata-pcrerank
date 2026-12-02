# Sata-PCR replication materials

Sata-PCR routes a code-generation budget using public test results and uses pairwise counterexample probes to select among tied candidates. This release provides frozen evaluation data and an offline analysis. Reproducing the comparisons below requires Python 3.8 or newer and no API credentials.

```shell
python reproduce.py
```

## Same-pool replay

Each of the 600 rows in `data/replay.csv` corresponds to one model, dataset, public-test tier, task and repeat. B1 uses a separate generation trajectory. Public and PC use the same SATA-generated pool. The public rule takes the earliest valid, non-infrastructure candidate with the highest public score. An empty choice is scored as unsuccessful. Correctness flags are frozen hidden-test outcomes. Only the within-pool PC versus public contrast isolates the selection change.

| Model | Dataset | Tier | Runs | B1 | Public | PC |
|---|---|---|---:|---:|---:|---:|
| DeepSeek-Flash | LCB | S1 | 126 | 84 | 88 | 91 |
| DeepSeek-Flash | LCB | S_all | 126 | 89 | 91 | 91 |
| Qwen3.8-Flash | LCB | S_all | 126 | 71 | 77 | 78 |
| DeepSeek-Flash | CC | S1 | 74 | 18 | 11 | 12 |
| DeepSeek-Flash | CC | S_all | 74 | 12 | 14 | 14 |
| Qwen3.8-Flash | CC | S_all | 74 | 9 | 9 | 10 |

LCB is LiveCodeBench and CC is CodeContests. S1 exposes one public execution test to selection. S_all uses the full public suite. Qwen rows use the revised P0 protocol. The script computes exact two-sided sign-flip tests after combining repeats within tasks.

## Costs and additional experiments

`data/qwen_p0/all_attempt_costs.csv` contains settled USD totals. Dividing both arms by the same number of attempted runs gives a P0 cost change of −9.0% on LCB and +9.7% on CC. The original P0 arm table used only billed baseline jobs in its baseline cost denominator. Use the all-attempt file for the manuscript comparison.

Other data directories provide original summaries from the DeepSeek main runs, matched selectors, probe reasoning and JSON ablations, the original Qwen experiments, BigCodeBench-Hard and SWE-bench patch-pool selection. Their denominators and units are specific to each experiment. In particular, the SWE table separates imputed generation and shared-cache verification costs. The original Qwen arm table includes cumulative historical spend and should not be used as a clean rerun cost for the S1 JSON verifier.

`method_snapshot/` contains the algorithmic routing and selection source, including probe and judge templates. These files document the evaluated method and depend on the original runtime for live model calls. The offline command uses only the Python standard library. This release distributes derived results; benchmark inputs, hidden test suites, model responses and billing accounts are excluded.

Benchmark sources: [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench), [CodeContests](https://github.com/google-deepmind/code_contests), [SWE-bench](https://github.com/SWE-bench/SWE-bench), [BigCodeBench](https://github.com/bigcode-project/bigcodebench).
