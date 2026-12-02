# Sata-PCR replication materials

Sata-PCR routes a code-generation budget using public test results and uses pairwise counterexample probes to select among tied candidates. This release provides frozen evaluation data and an offline analysis. Reproducing the comparisons below requires Python 3.8 or newer and no API credentials.

```shell
python reproduce.py
```

## Same-pool replay

The table reports the percentage of runs that passed hidden tests. B1 uses an independently generated pool. The public-score rule and PC-Rerank select from the same SATA pool, so their paired difference measures the contribution of reranking with generation held fixed.

| Model | Dataset | Public tests | B1 | Public score | PC-Rerank | PC − public (pp) | Exact p |
|---|---|---|---:|---:|---:|---:|---:|
| DeepSeek-Flash | LiveCodeBench | Single | 66.7% | 69.8% | 72.2% | +2.38 | 0.250 |
| DeepSeek-Flash | LiveCodeBench | Full | 70.6% | 72.2% | 72.2% | 0.00 | 1.000 |
| Qwen3.8-Flash | LiveCodeBench | Full | 56.3% | 61.1% | 61.9% | +0.79 | 1.000 |
| DeepSeek-Flash | CodeContests | Single | 24.3% | 14.9% | 16.2% | +1.35 | 1.000 |
| DeepSeek-Flash | CodeContests | Full | 16.2% | 18.9% | 18.9% | 0.00 | 1.000 |
| Qwen3.8-Flash | CodeContests | Full | 12.2% | 12.2% | 13.5% | +1.35 | 1.000 |

Differences use unrounded rates. The two-sided exact sign-flip test pairs PC-Rerank with public-score selection and groups repeats by task. The largest observed gain from reranking was on LiveCodeBench with a single public test. On CodeContests in that setting, reranking improved selection within the SATA pool, while end-to-end success remained below B1.

The public-score rule picks the earliest valid candidate with the highest public score after excluding infrastructure failures. Runs with no selection count as unsuccessful. Qwen results use the revised P0 protocol. Run-level outcomes, task identifiers, and repeats are available in `data/replay.csv` for checking denominators and reproducing the paired comparisons.

## Costs and additional experiments

`data/qwen_p0/all_attempt_costs.csv` contains settled USD totals. Dividing both arms by the same number of attempted runs gives a P0 cost change of −9.0% on LCB and +9.7% on CC. The original P0 arm table used only billed baseline jobs in its baseline cost denominator. Use the all-attempt file for the manuscript comparison.

Other data directories provide original summaries from the DeepSeek main runs, matched selectors, probe reasoning and JSON ablations, the original Qwen experiments, BigCodeBench-Hard and SWE-bench patch-pool selection. Their denominators and units are specific to each experiment. In particular, the SWE table separates imputed generation and shared-cache verification costs. The original Qwen arm table includes cumulative historical spend and should not be used as a clean rerun cost for the S1 JSON verifier.

`method_snapshot/` contains the algorithmic routing and selection source, including probe and judge templates. These files document the evaluated method and depend on the original runtime for live model calls. The offline command uses only the Python standard library. This release distributes derived results; benchmark inputs, hidden test suites, model responses and billing accounts are excluded.

Benchmark sources: [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench), [CodeContests](https://github.com/google-deepmind/code_contests), [SWE-bench](https://github.com/SWE-bench/SWE-bench), [BigCodeBench](https://github.com/bigcode-project/bigcodebench).
