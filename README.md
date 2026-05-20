# GRASP — Code Release

Code for:

> **GRASP: Deterministic Argument Ranking in Interaction Graphs**
> Diganta Misra, Antonio Orvieto, Rediet Abebe, Volkan Cevher
> [Paper page & live demo](https://digantamisra98.github.io/grasp/)

The dataset used by this code is released separately on HuggingFace as [Xa9aX/StructDebate](https://huggingface.co/datasets/Xa9aX/StructDebate).

---

## Repository structure

```
motions_50.txt                        50 debate motions used in the paper
01_build_structdebate_openrouter.py   Step 1 — generate the StructDebate dataset
02_generate_rankings.py               Step 2 — run GRASP, RAW, and RAW+SS ranking
03_evaluate_rankings.py               Step 3 — compute all evaluation metrics
analysis.ipynb                        Notebook — reproduce all figures and tables
```

---

## Prerequisites

```bash
pip install pandas numpy scipy tqdm aiohttp \
            matplotlib networkx scikit-learn \
            datasets           # optional, for loading StructDebate from HuggingFace
```

An [OpenRouter](https://openrouter.ai/) API key is required for Steps 1 and 2 (argument generation and NLI scoring). The key is never stored server-side; you supply it at runtime via the environment variable below.

---

## Usage

### Step 1 — Build StructDebate (optional — dataset already on HuggingFace)

If you want to regenerate the dataset from scratch:

```bash
export OPENROUTER_API_KEY="sk-or-..."

python 01_build_structdebate_openrouter.py \
    --motions-file ../motions_50.txt \
    --out-dir structdebate_raw \
    --concurrency 10
```

Outputs `structdebate_raw/pool_rows.parquet` and `structdebate_raw/multiturn_rows.parquet`.

Alternatively, download the pre-built dataset from HuggingFace:

```python
from datasets import load_dataset
ds = load_dataset("Xa9aX/StructDebate")
ds["pool"].to_pandas().to_parquet("structdebate_pool.parquet")
ds["multiturn"].to_pandas().to_parquet("structdebate_multiturn.parquet")
```

### Step 2 — Generate rankings

```bash
export OPENROUTER_API_KEY="sk-or-..."

python 02_generate_rankings.py \
    --pool-path structdebate_raw/pool_rows.parquet \
    --mt-path   structdebate_raw/multiturn_rows.parquet \
    --out-dir   ranking_outputs \
    --methods   grasp,raw,raw_ss \
    --nli-concurrency 40 \
    --rank-concurrency 10
```

Outputs NLI pair parquets (`nli_pairs__*.parquet`) and ranking parquets (`grasp_rankings__*.parquet`, `raw_rankings__*.parquet`) inside `ranking_outputs/`.

### Step 3 — Evaluate

```bash
python 03_evaluate_rankings.py \
    --pool-path   structdebate_raw/pool_rows.parquet \
    --mt-path     structdebate_raw/multiturn_rows.parquet \
    --ranking-dir ranking_outputs \
    --out-dir     eval_outputs
```

Outputs ~15 CSV files to `eval_outputs/`.

### Analysis notebook

Open `analysis.ipynb` and set the two paths in the **Configuration** cell:

```python
RANKINGS_DIR = Path("ranking_outputs")   # output of Step 2
NLI_DIR      = RANKINGS_DIR             # same directory

STRUCTDEBATE_POOL_PATH      = Path("structdebate_pool.parquet")
STRUCTDEBATE_MULTITURN_PATH = Path("structdebate_multiturn.parquet")
```

Then run all cells top-to-bottom. The notebook reproduces all figures and quantitative tables from the paper and saves PDFs to a `figs/` directory.

---

## GRASP variants

| Method | Description |
|---|---|
| `grasp` | Base GRASP: α=1, β=0.6, damp=0.9 |
| `grasp_winf` | GRASP with infinite-degree normalisation on W |
| `grasp_w1` | GRASP with L1-normalised W |
| `grasp_winf_dnorm` | `grasp_winf` + D-rescaling |
| `grasp_w1_dnorm` | `grasp_w1` + D-rescaling |
| `raw` | Direct LLM ranking (no graph) |
| `raw_ss` | RAW + self-consistency sampling |

---

## Citation

```bibtex
@misc{misra2026graspdeterministicargumentranking,
      title={GRASP: Deterministic argument ranking in interaction graphs}, 
      author={Diganta Misra and Antonio Orvieto and Rediet Abebe and Volkan Cevher},
      year={2026},
      eprint={2605.19141},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.19141}, 
}
```

## License

Code: [MIT](LICENSE)
Dataset ([Xa9aX/StructDebate](https://huggingface.co/datasets/Xa9aX/StructDebate)): CC BY 4.0
