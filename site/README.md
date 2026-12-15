# Apertus on AMD website

This Quarto project is separate from the training runner and does not need the runner’s dependencies or cluster artifacts.
Install [Quarto](https://quarto.org/docs/get-started/) and Python 3, then run `quarto preview site` or `quarto render site` from the repository root.
The pre-render hook builds the SVG from the checked-in CSV using the Python standard library.

The CSV contains the native logged update times and throughput from job `789768`.
The second row is the cumulative mean through update 2, as printed by Megatron.
The 11–26 aggregate is computed from the total tokens and the sum of elapsed update times, not the arithmetic mean of per-update rates.
No data exist for updates 27–60 of this run.

## About the retrospective

`index.qmd` records what the project team tried, observed, and concluded.
The summary before the timeline lists the image changes, Megatron changes, and tuning that the best measured run used.
The timeline follows Images, Megatron, and Launcher in that order.
The cards give the main result for each track.
Performance strips identify the job, update window, routing, and type of comparison for selected training results.
They do not combine component timings and training results into one trend.
Expandable notes hold technical details for selected cases.
The Chonk diagrams compare the early BF16 recipe with the revised native-FP8 execution.
The head diagrams also distinguish repeated loss reduction from logits replay with saved row statistics.
`images.qmd` records the inspected image digests, package versions, and the communication paths used in the experiments.
The page does not prescribe a performance workflow or claim that the gains transfer to other workloads.

The prose uses short sentences inspired by [ASD-STE100 guidance](https://www.asd-ste100.org/about_STE.html#article07-3g).
It retains exact technical names, flags, paths, and measured values.

The [experiment ledger](../experiments/EXPERIMENTS.md), [measurement policy](../experiments/PERFORMANCE.md), and [optimization backlog](../experiments/CHONK-OPTIMIZATIONS.md) hold the project’s technical records.
The page distinguishes component checks, standalone timings, matched comparisons, and promotion decisions.

Pages does not include these local evidence files:

| Claim | Local evidence |
|---|---|
| Imanol’s reference and the Mid-4B cold/warm pair | `artifacts/investigations/compilation-performance/{REFERENCE-COMPARISON,FINAL-SUMMARY}.md` |
| Stock unbatched and async-batched P2P | `artifacts/investigations/chonk-async-p2p/{UNBATCHED-789768,EP16-PARITY-776922-777069}.md` |
| Standalone `801165` and failed image parity | `artifacts/investigations/chonk-primus268-image-ab/README.md` and the linked `output/checks.json` and `image-parity-801030-vs-801047.json` |
| Matched layout jobs `805957` and `806022` | `output/checks.json` in each run linked from the experiment ledger |
| Matched SM-count jobs `805957` and `806167` | `output/checks.json` in each run linked from the experiment ledger |
| EP16 `806002` launch sizing and `806007` chunk screen | `ep-tuning-verification.json` in each run linked from the experiment ledger |
| Saved cross-entropy statistics: component, seed, and standalone `807665` | [Experiment ledger](../experiments/EXPERIMENTS.md#saved-cross-entropy-statistics-standalone-warm-result), with all training samples in `output/checks.json` and the final rank and cache status in `result.json` |
| Fused FP32 weight gradient: component, seed `808000`, and standalone `808116` | [Experiment ledger](../experiments/EXPERIMENTS.md#fused-weight-gradient-standalone-warm-result), with all 26 updates and restored helper checks in `output/checks.json` |

## Pages setup

In GitHub, set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**.
Once this project is on `main`, run **Publish Quarto site** from the **Actions** tab to deploy.
The workflow is manual and uploads only `site/_site`.
