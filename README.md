# vlm-hallucination-analysis

Exploring object hallucination in vision-language models using POPE, logistic regression, and FP-Growth-based association rule mining.

This repository investigates object-existence false positives across **18,000 deterministic VLM evaluations** (9,000 per model across 500 MSCOCO `val2014` images and the `random`, `popular`, and `adversarial` POPE splits) comparing **LLaVA-1.5-7B** (4-bit NF4 quantization) and **Qwen2.5-VL-3B-Instruct** (FP16), enriched with COCO instance annotations, image-clustered logistic regression ($G = 500$ image clusters), and out-of-sample FP-Growth association rule validation with Benjamini--Hochberg FDR ($q < 0.05$).

## Repository Structure

* Existing data and preprocessing scripts in the repository root / source directory (POPE split merging and schema/ID checks, MSCOCO `val2014` image retrieval and integrity checks, `instances_val2014.json` joins, feature engineering for clutter/diversity/popularity/co-occurrence/scene anchors, and image-disjoint 70/30 discovery/validation splits with `seed=42`).
* Kaggle notebook (`.ipynb`) for running deterministic VLM inference (`do_sample=False`, `max_new_tokens=16`), token-level `"yes"`/`"no"` normalization, image-clustered logistic regression, FP-Growth mining on the 350-image discovery split, and out-of-sample validation on the 150-image held-out split.
* `README.md` — Project overview, setup/execution guide, and links to external data/artifacts if needed.

## Setup and Requirements

* **Python:** Python 3.10+ (or Kaggle GPU environment with CUDA support).
* **Core Packages:** `numpy`, `pandas`, `scipy`, `statsmodels`, `mlxtend` (for FP-Growth), `torch`, `transformers`, `accelerate`, `bitsandbytes` (for 4-bit NF4 LLaVA-1.5-7B), and `Pillow`.
* **Dataset Files:** POPE splits (`pope_random.json`, `pope_popular.json`, `pope_adversarial.json`), MSCOCO `val2014` images, and `instances_val2014.json`.

## How to Run

### 1. Data Preprocessing and Feature Enrichment
Run your existing data scripts in order from the repository root:
1. Merge and validate the three POPE splits and verify the 500 MSCOCO `val2014` images against `instances_val2014.json`.
2. Compute scene and query features (`clutter`, `diversity`, `log_freq`, `max_cooccurrence_prob`, and top-15 `scene_has=<category>` flags), discretize tiers (`freq_tier`, `clutter_tier`, `coocc_tier`), and create the image-disjoint 70/30 split (`seed=42`).

### 2. VLM Inference, Clustered Regression, and FP-Growth Validation (Kaggle Notebook)
1. Upload the notebook (`.ipynb`) and the preprocessed dataset/feature files to **Kaggle** (enable a GPU accelerator with sufficient VRAM for 4-bit LLaVA-1.5-7B and FP16 Qwen2.5-VL-3B-Instruct).
2. Execute the notebook cells top-to-bottom to:
   * Run deterministic greedy decoding on all 9,000 queries per model and normalize outputs to `"yes"` / `"no"`.
   * Fit image-clustered logistic regression ($N = 4,500$ negative probes per model, $G = 500$ clusters) to obtain standardized odds ratios ($\text{OR}_{\text{SD}}$).
   * Mine candidate rules on the 350-image discovery split via FP-Growth (`min_support=0.006`, `min_lift=1.50`, max antecedent length 4) and validate on the 150-image held-out split using one-sided Fisher's exact tests, BH-FDR ($q < 0.05$), and cluster-robust binomial CIs.

## Large Files, Data, and Outputs
* Raw/large files (such as MSCOCO `val2014` images, model weights/caches, or full output bundles) are kept out of Git where large; if you host external data, notebook outputs, or supplementary bundles on Google Drive or Kaggle, add the link here:
  * **GitHub Repository:** `https://github.com/vi-decodes/vlm-hallucination-analysis`
  * **Kaggle / Google Drive Link (if applicable):** `https://www.kaggle.com/code/vihaaterkar/vlm-hallucination-data-mining`