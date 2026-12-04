# Three Seed Evaluation

Open `index.html` directly in a browser. No server, package installation, or external resources are needed to view the page. Use the seed checkboxes for individual curves, focus or hover on a point to read it, and filter the evaluation table by seed.

- `data/evaluations.csv` contains the 75 selected observations. Seed 0 values use the original JSONL precision and were checked against Luke's published CSV within its rounding precision.
- `data/evaluation_provenance.csv` preserves every evaluation row and its original source path, line number, and selection flag.
- `data/cross_seed.csv` contains means and sample standard deviations for three seeds at common measured steps.
- `data/summary.csv`, `data/jobs.csv`, and `data/base_policy.csv` contain the per-seed summary, all six job records, and the eight-checkpoint baseline screen.
- `data/sources.json` identifies the exact revisions, checkpoint digest, snapshot, and coverage checks.
- `figures/` contains 300 DPI PNGs and vector PDFs for each chart.

To rebuild from an existing Oscar snapshot, run `python build.py <snapshot-directory>` with Pandas and Matplotlib installed. The script uses the adjacent `seed0/` sources and published checkpoint screen. The Oscar snapshot is in the existing local `Research_Analysis/Raw_Data/` folder and is kept outside this page directory. It contains the original metrics, Slurm and training logs, path mapping, and environment and checkpoint records. No weights are required.

Training completion is verified independently from evaluation. There are 25 measured evaluations per seed through 480,000 steps, and the runs train through the 500,000-step target. Resume counters and estimated environment interactions are distinguished in the run table. Successful rollouts ended earlier across the measured series, but these results cover only three seeds on one simulated task, and the baseline used a separate 30-episode evaluation.
