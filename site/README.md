# Apertus on AMD website

This Quarto project is separate from the training runner and does not need the runner’s dependencies or cluster artifacts.
Install [Quarto](https://quarto.org/docs/get-started/) and Python 3, then run `quarto preview site` or `quarto render site` from the repository root.
The pre-render hook builds the SVG from the checked-in CSV using the Python standard library.

The CSV contains the native logged update times and throughput from job `789768`.
The second row is the cumulative mean through update 2, as printed by Megatron.
The 11–26 aggregate is computed from the total tokens and the sum of elapsed update times, not the arithmetic mean of per-update rates.
No data exist for updates 27–60 of this run.

## Editing the retrospective

Add selected milestones to `index.qmd` in phase order, keeping the Images, Megatron, and Launcher cards in that reading order.
Link to tracked or upstream evidence when possible; the site must still render without ignored `artifacts/`.
Use the [experiment ledger](../experiments/EXPERIMENTS.md), [measurement policy](../experiments/PERFORMANCE.md), and optimization backlog (`experiments/CHONK-OPTIMIZATIONS.md`) when refreshing the story.
Label component checks, historical references, standalone timing, matched comparisons, and promotion separately.

Some results in the draft were cross-checked against local records not shipped on Pages:

| Claim | Local evidence |
|---|---|
| Imanol’s reference and the Mid-4B cold/warm pair | `artifacts/investigations/compilation-performance/{REFERENCE-COMPARISON,FINAL-SUMMARY}.md` |
| Standalone `801165` and failed image parity | `artifacts/investigations/chonk-primus268-image-ab/README.md` and the linked `output/checks.json` and `image-parity-801030-vs-801047.json` |
| EP16 `806002` launch sizing | `artifacts/primus268-qualification/runs/chonk-uccl-ep16-sms-primus268/20261214T140631Z-51874030/ep-tuning-verification.json` |

## Pages setup

In GitHub, set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**.
Once this project is on `main`, run **Publish Quarto site** from the **Actions** tab to deploy.
The workflow is manual and uploads only `site/_site`.
