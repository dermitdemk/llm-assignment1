<!--
  Hand-in README for assignment 1.
  Every section carries an HTML comment naming the requirement it satisfies.
  HTML comments are invisible in the rendered view but visible when editing.
  NOTE: this file sits in practicals/assignment1/. If you hand in this whole
  repository, either make this file the top-level README.md or add a short
  pointer at the very top of the course README.md.
-->

# Assignment 1 — a 28M-parameter decoder, tied vs. separate output weights

<!-- ANFORDERUNG (assignment.md §Submission): "Hand in one GitHub repository
     containing your report, source code, commands, tests and bug demonstration.
     Its README must explain how to run the code and link to the uploaded models."
     -> Diese README nennt alle Bestandteile, die Befehle und den Modell-Link. -->

This repository is the submission of assignment 1 of the course Fundamentals of LLMs .
It contains the required code to train a model, one baseline and one variant with links to the models on Hugging Face, and the 3 tests with explanations.  

Path to report: [`report/main.pdf`](report/main.pdf)


| Run | Feature | Parameters | Best validation bpb |
|---|---|---|---|
| `a1-baseline` | output projection tied to the input embedding | 27,795,968 | **1.3341** |
| `a1-variant` | separate output projection (`--output-weights separate`) | 29,893,120 | 1.3446 |



---

## 1. Trained models (Hugging Face)

<!-- ANFORDERUNG (assignment.md §Submission): "Include the Hugging Face repository
     link, full revision ID and upload receipt (a1-receipt.json) in your GitHub
     repository. The revision ID identifies the exact uploaded version to grade."
     ANFORDERUNG (submission.md §5): "In the repository README, explain how to run
     the code and include the Hugging Face repository link and full revision ID
     from the receipt."
     ANFORDERUNG: "Keep the checkpoint files on Hugging Face rather than committing
     them to GitHub." -> runs/ und data/ sind in .gitignore, hier nur der Link. -->

| | |
|---|---|
| Model repository | https://huggingface.co/dermitdemk/llm-assignment1 |
| **Full revision ID** | `3b5d2248521012ab68f2bf9e32e3b11c2633ad5e` |
| Commit URL | https://huggingface.co/dermitdemk/llm-assignment1/commit/3b5d2248521012ab68f2bf9e32e3b11c2633ad5e |
| Upload receipt | [`../submissions/a1-receipt.json`](../submissions/a1-receipt.json) |
| Manifest checksum | `12a2331723175b0e30b4a174e5e1f426944cb58c0c48159cd5a91cbbb6b1ec9e` |

One public repository holds both models in separate directories, as produced by
the supplied packaging script:

```
baseline/   best.pt, source/, run.json, metrics.jsonl, tokenizer.json, environment.txt
variant/    same files for the modified model
tests/      test_student.py (our three tests)
manifest.json, README.md
```

The checkpoints (111 MB and 120 MB) are **not** in this GitHub repository; they
live on Hugging Face only.

---

## 2. Repository layout

<!-- ANFORDERUNG (assignment.md §Files and report): "Source code and commands to
     run it." -> Abschnitt 4/5 unten. -->

```
practicals/
  assignment1/
    code/                  model.py, train.py, components.py, tools.py, helpers/
    configs/               laptop.json, final.json
    tests/                 supplied tests + test_student.py (our three tests)
    train.sbatch           Slurm job for GSC1 (account idea_stud, gpu partition)
    gpu-check.sbatch       five-minute GPU smoke test
    assignment.md, submission.md
    report/
      main.tex             the two-page report
      test-explanations.tex  test explanations + bug demonstration
      charts/              figures exported from Weights & Biases
      README.md            how to compile / upload the report
    data/                  not in git: splits and encoded token files
  submissions/
    a1-receipt.json        upload receipt (committed on purpose)
```

Everything listed under `data/` and `runs/` is reproducible with the commands
below and is excluded from git (`.gitignore`).

---

## 3. Environment

<!-- ANFORDERUNG (assignment.md §Files and report): "Source code and commands to
     run it." -->

Python 3.12, PyTorch, `numpy`, `pytest`, `tokenizers`, `huggingface_hub`,
`matplotlib` (see `assignment1/code/requirements.txt`). Two environments are used
and are **not** interchangeable: the laptop runs a CPU build, GSC1 a CUDA 12.8
build.

```sh
cd practicals
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install numpy pytest
uv pip install -r assignment1/code/requirements.txt
uv pip install torch --torch-backend=cpu        # laptop; on GSC1: --torch-backend=cu128
uv pip freeze > environment.txt
```

Both runs used `torch 2.11.0+cu128` on GSC1; the exact package set of each run is
recorded in `runs/<run>/environment.txt` and `run.json`.

---

## 4. Data preparation

<!-- ANFORDERUNG (assignment.md §Files and report): "Source code and commands to
     run it." -->

```sh
# 1. download the supplied FineWeb subsample (1.6 GB, no login required)
hf download idealab-cs2/fundamentals-of-llms-training-data training-data.txt source.json \
  --repo-type dataset --revision 9624da983649aa6c90f4dbb260b2b9c87de5350c \
  --local-dir data/raw

# 2. document-level split: 2 % validation, seed 0, nested laptop subsets
python assignment1/code/tools.py split-data --input data/raw/training-data.txt \
  --out data/a1/splits --val-fraction 0.02 --seed 0 \
  --laptop-train-bytes 20971520 --laptop-val-bytes 1048576

# 3. one 4096-token BPE tokenizer, trained on the training split only
python assignment1/code/tools.py train-tokenizer --input data/a1/splits/train.txt \
  --out data/a1/tokenizer --vocab-size 4096

# 4. encode: small subsets for local checks, full splits for the GPU runs
python assignment1/code/tools.py prepare \
  --input data/a1/splits/laptop-train.txt --val-input data/a1/splits/laptop-val.txt \
  --out data/a1/laptop --tokenizer data/a1/tokenizer/tokenizer.json
python assignment1/code/tools.py prepare \
  --input data/a1/splits/train.txt --val-input data/a1/splits/val.txt \
  --out data/a1/final --tokenizer data/a1/tokenizer/tokenizer.json
```

Split summary (from `data/a1/splits/split.json`): 530,198 training documents
(452,175,943 tokens, 1.578 GB), 10,843 validation documents (9,168,485 tokens,
32.0 MB), zero exact duplicates, 1.11 epochs at the 500M-token budget.

---

## 5. Training

<!-- ANFORDERUNG (assignment.md §Files and report): "Source code and commands to
     run it." -->

Local development run:

```sh
python assignment1/code/train.py --config assignment1/configs/laptop.json \
  --data data/a1/laptop --out runs/laptop-baseline --device cpu
```

The two reported runs on GSC1 (one RTX 2080 Ti each, account `idea_stud`,
partition `gpu`, node IT010146). `--time` overrides the 6 h default in
`train.sbatch`, because a full run takes about 7 h when the node is busy:

```sh
sbatch --time=09:00:00 assignment1/train.sbatch data/a1/final runs/a1-baseline
sbatch --time=09:00:00 assignment1/train.sbatch data/a1/final runs/a1-variant \
  --output-weights separate
```

Both commands start from random weights with seed 0 and differ only in
`output_weights`. Optional Weights & Biases logging:
`--wandb-project fllm --wandb-entity erik-koppenhagen-uni --wandb-name <name>`.
Each run directory contains `metrics.jsonl`, `best.pt`, `last.pt`, `run.json`
(model, data and environment settings) and `source/` (the code that produced it).

A finished run ends with `"step": 30518, "tokens": 500006912` on the last line of
`metrics.jsonl`:

```sh
tail -1 runs/a1-baseline/metrics.jsonl
```

---

## 6. Evaluation, plots and generation

<!-- ANFORDERUNG (assignment.md §Files and report): "Source code and commands to
     run it." plus the required "training and validation loss plots". -->

```sh
# validation bits per byte on arbitrary text (held-out evaluation)
python assignment1/code/tools.py evaluate runs/a1-baseline/best.pt --text "..." --device cpu

# loss curves for both runs
python assignment1/code/tools.py plot-runs runs/a1-baseline runs/a1-variant --out comparison.png

# sample text (greedy/sampling, seed fixed)
python assignment1/code/tools.py generate runs/a1-baseline/best.pt \
  --prompt "The purpose of a library is" --tokens 40 --seed 0 --device cpu
```

---

## 7. Tests and bug demonstration

<!-- ANFORDERUNG (assignment.md §Tests): "Add three tests to
     assignment1/tests/test_student.py ... For each test, describe a bug it
     catches and something it would miss. For one test, demonstrate that it
     catches a bug ... Submit the corrected code, the bug's code change and both
     test outputs."
     ANFORDERUNG (assignment.md §Submission): "tests and bug demonstration". -->

```sh
python -m pytest assignment1/tests                   # supplied + our three tests

```
#### test prompt generation

```
def test_prompt_genetation():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

    torch.manual_seed(0)
    model = GPT(Config(vocab_size=32, context=8, layers=1, heads=2, width=16))
    

    prompt = [1, 5, 7]                
    count = 2
    out1 = model.generate(prompt, count=count, temperature=0.0, top_k=0, stop=None)
    out2 = model.generate(prompt, count=count, temperature=0.0, top_k=0, stop=None)
    assert len(out1)==len(prompt)+count
    assert out1==out2
    assert out1[:len(prompt)] == prompt
```
Here the generation of text is tested. Specifically, that the model, if the temperature is set to 0 behaves deterministically and always chooses the word with the highest probability, which makes it repetitious. Furthermore, it tests if the model enforces the length requirement in its answer.  
This test fails if you change line 228 in hile model.py.
```
for _ in range(count): ## correct version
for _ in range(count+1): ## wrong version

```
In this case the length of the returned answer would be wrong.  

This test would miss if a mistake in training happened to the model. Also, it does not test if the temperature works if it's != 0. If the model would always predict the word with the highest probability, the test would also pass.

#### Test attention matrix
```
def test_attention_matrix(monkeypatch):          # Name der Fixture = Parametername
       torch.manual_seed(0)
       model = GPT(Config(vocab_size=32, context=8, layers=1, heads=2, width=16))
       attn = model.blocks[0].attn                  # das Modul, das wir beobachten
       B, T, C = 2, 6, 16
       x = torch.randn(B, T, C)

       seen = {}
       original = F.softmax                         # VOR dem Patchen merken

       def spy(tensor, dim=None, *args, **kwargs):
           result = original(tensor, dim=dim, *args, **kwargs)
           seen["scores"] = tensor.detach().clone()
           seen["weights"] = result.detach().clone()
           return result

       monkeypatch.setattr(torch.nn.functional, "softmax", spy)   # kein try/finally nötig

       attn(x, model.cos, model.sin)                # ← dieser Aufruf löst den Spion aus

       w = seen["weights"]                          # [B, H, T, T]
       #print(w)
       s = seen["scores"]
       #print(s)

       for t in w:
           for m in t:
            n = len(m)
            c = 0
            #print(m)
            for i in m:
                    print(i)
                    
                    i = list(i)
                    c+=1
                    assert (i[c:].count(0)==n-c), "die zukunfgt ist nicht 0"
                    assert np.mean(np.array(i)>=0)==1
                    assert math.isclose(sum(i),1,rel_tol=1e-5), f"die summe ist nicht 1 sondern: {sum(i)}"

```
This test tests the attention matrix. Specifically, it tests that the attention of the future tokens is all 0 and that all individual attentions are greater than or equal to 0. Also, it tests that the sum of the attention is always 1. This is required because it is supposed to follow the rules of probability.  

The test would not catch it if the size of the attention matrix were wrong as long as it sticks to the rules of probability.

#### test make target
```
def test_make_target(): 
    windos = torch.arange(18).reshape(2, 9)
    inputs, targets = make_targets(windos)
    assert torch.equal(inputs, windos[:,:-1])
    assert torch.equal(targets, windos[:,1:])
```
This test tests if, in learning, the target of what is supposed to be predicted by the model is correctly selected.

I would say this test almost completely tests the functionality of make winnkow because it basically does the same as the function itself. But if the error is outside the function or the window that gets passed to that function is wrong, the test would not catch that.


---

## 8. Report and figures

<!-- ANFORDERUNG (assignment.md §Files and report): "Report of at most two pages,
     containing: ... Test explanations may go in separate files outside the page
     limit." -->

[`report/main.tex`](report/main.tex) is the two-page report (compile with
`pdflatex main.tex`, or upload `report/` to Overleaf). It contains the required
loss plots, the parameter/token/bpb/runtime table, the split description with the
justification of the validation size, the expected effect and conclusion, and the
agent-use statement. [`report/test-explanations.tex`](report/test-explanations.tex)
holds the test explanations and the bug demonstration, which are allowed outside
the page limit.

---


<!-- ANFORDERUNG-CHECKLISTE (zum Löschen vor der Abgabe, oder als Nachweis lassen):
     [x] source code + commands      -> Abschnitte 2-6
     [x] three tests + explanations  -> Abschnitt 7 + report/test-explanations.tex
     [x] bug demonstration           -> Abschnitt 7 + report/test-explanations.tex §5
     [x] both checkpoints, tokenizer, settings, logs on Hugging Face -> Abschnitt 1
     [x] HF link, full revision ID, receipt in the GitHub repository -> Abschnitt 1
     [x] report of at most two pages -> Abschnitt 8
-->
