# Report folder (LaTeX)

Two-page report for assignment 1, ready to be uploaded to Overleaf.

```
report/
  main.tex                  # the 2-page report  <- edit this
  main.pdf                  # compiled preview
  test-explanations.tex     # three tests + bug demonstration (NOT part of the 2 pages)
  test-explanations.pdf
  charts/                   # figures exported from Weights & Biases
```

## Using it on Overleaf

1. Zip this folder: `cd assignment1 && zip -r report.zip report`
2. Overleaf → *New Project* → *Upload Project* → `report.zip`
3. Set `main.tex` as the main document (Menu → Main document).
4. `test-explanations.tex` is a second, independent document; compile it there with
   the same button by switching the main document, or keep it as a separate
   Overleaf project. Both compile with plain pdfLaTeX, no extra packages.

Locally: `pdflatex main.tex` and `pdflatex test-explanations.tex`.

## What still has to be filled in

All open items are marked in red as `[TODO: ...]` in the PDF.

| Where | What |
|---|---|
| `main.tex`, title block | your name, Matrikelnummer, submission date |
| `main.tex`, §Agent use | describe in **your own words** what you did with the agent, which model you used, and what you verified. This section must be honest; it is graded. |
| `test-explanations.tex`, §Test 3 | fix `test_make_target` in `assignment1/tests/test_student.py`: the three `torch.equal(...)` calls have no `assert`, so the test passes unconditionally. The corrected version is printed in the box. Then delete the red warning box and re-run the suite. |

## Figures

The charts in `charts/` come from the W&B project (`fllm`, runs `a1-baseline` and
`a1-variant`) and are used as follows:

| File | Panel | Used |
|---|---|---|
| `Section-2-Panel-4-...png` | training loss | Fig. 1a |
| `Section-2-Panel-1-...png` | validation loss | Fig. 1b |
| `Section-2-Panel-3-...png` | validation bits per byte | Fig. 1c |
| `Section-2-Panel-0-...png` | validation tokens | not used (constant 9,168,485) |
| `Section-2-Panel-2-...png` | validation bytes | not used (constant 32,032,932) |
| `Section-2-Panel-5-...png` | tokens | not used (duplicates the x-axis) |

If you prefer larger, publication-style plots, regenerate them from the local logs
on GSC and replace the files (keep the file names, or adjust `main.tex`):

```sh
python assignment1/code/tools.py plot-runs runs/a1-baseline runs/a1-variant --out comparison.png
scp 24koppen@l1.gsc1.uni-graz.at:/cl_tmp/24koppen/llm-course/fundamentals-of-llms-course/practicals/comparison.png charts/
```

## Numbers used in the report (all from the runs, for re-checking)

| | baseline | variant |
|---|---|---|
| parameters | 27,795,968 | 29,893,120 |
| best val bpb | 1.3341 | 1.3446 |
| val loss (nats/token) | 3.2308 | 3.2562 |
| trained tokens | 500,006,912 | 500,006,912 |
| runtime | 24,999.9 s | 19,535.2 s |
| s per step | 0.819 | 0.640 |
| grad norm median / max | 0.407 / 15.5 | 0.382 / 23.2 |
| final train loss (last batch) | 3.1113 | 3.1319 |

Data: val fraction 0.02, seed 0, 530,198 train / 10,843 val documents,
452,175,943 train tokens, 9,168,485 val tokens, 3.491 bytes per token,
1.106 epochs at the 500M budget, 0 duplicates.

Extra context used in the text: laptop runs (0.95M parameters) 2.8038 bpb (tied)
vs 2.8243 (separate) vs 2.7983 (GELU); final GELU run 1.3434 bpb (+0.0093).

## Notes

- `charts/` contains PNG at 289×237 px. They are readable but small; if the
  reviewers want more detail, regenerate with `plot-runs` (see above).
- The report deliberately does **not** include the extra GELU run as a figure —
  it is only mentioned in the discussion, because the assignment asks for a
  comparison of the two submitted models.
- Keep `main.pdf` out of git if you do not want binaries in the repository; the
  assignment only requires the sources and the GitHub link.
