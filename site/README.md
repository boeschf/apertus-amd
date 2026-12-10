# Apertus on AMD website

This Quarto project is separate from the training runner and does not need the runner’s dependencies or cluster artifacts.
Install [Quarto](https://quarto.org/docs/get-started/) and Python 3, then run `quarto preview site` or `quarto render site` from the repository root.
The pre-render hook builds the SVG from the checked-in CSV using the Python standard library.

The CSV contains the native logged update times and throughput from job `789768`.
The second row is the cumulative mean through update 2, as printed by Megatron.
The 11–26 aggregate is computed from the total tokens and the sum of elapsed update times, not the arithmetic mean of per-update rates.
No data exist for updates 27–60 of this run.

In GitHub, set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**.
Once this project is on `main`, run **Publish Quarto site** from the **Actions** tab to deploy.
The workflow is manual and uploads only `site/_site`.
