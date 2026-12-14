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
The timeline follows Images, Megatron, and Launcher in that order.
The cards give the main result for each track.
Expandable notes hold technical details for selected cases.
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
| Standalone layout screen `805957` | `artifacts/primus268-qualification/runs/chonk-vpp2-layer37-warm26-primus268/20261214T132154Z-195044c9/output/checks.json` |
| EP16 `806002` launch sizing and `806007` chunk screen | `ep-tuning-verification.json` in each run linked from the experiment ledger |

## Pages setup

In GitHub, set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**.
Once this project is on `main`, run **Publish Quarto site** from the **Actions** tab to deploy.
The workflow is manual and uploads only `site/_site`.
