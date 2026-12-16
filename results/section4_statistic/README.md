# The statistic of Section 4

`E[rho * m_B * (1/2 - F_A(Y_A))]` for the fully trained models, five data sets,
three seeds, from the one-shot draws behind the paper's main table (4 draws).
PhysioNet is left out: span grouping leaves it no pairs in different groups.

- `runs.csv`: one row per run, in units of 1e-3, with the standard error over
  windows and the one-shot CRPS next to the stored one.
- `table.csv`: mean of the three seeds, as in the appendix table. The standard
  error combines the three seeds as if they were independent.
- `appendix.tex`: the paragraph and table for the appendix of the paper.

Computed from the trained models at commit `dfa60b7`; nothing was trained. Forty
runs used an L4 GPU on Modal, with a copy of this calculation, and five a CPU
(the `device` column). The one-shot CRPS is within 0.01% of the stored score on
the GPU and within 0.4% on the CPU. To repeat them:

    PYTHONPATH=src python scripts/section4_statistic.py --device cuda
