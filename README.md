# Molecular Water Solubility Prediction

An introductory machine learning project predicting aqueous solubility from
small-molecule structures. The first baseline uses eight RDKit descriptors and
a random forest. Small MLP implementations are provided in scikit-learn and PyTorch.

This project estimates experimental solubility labels in a public dataset. It
does not establish drug efficacy, safety, or suitability for clinical use.

## Data and target

- Dataset: [AqSolDB, Harvard Dataverse V1](https://doi.org/10.7910/DVN/OVHAW8).
- Reference: [Sorkun, Khetan and Er (2019)](https://www.nature.com/articles/s41597-019-0151-1).
- Original fields: `SMILES` (structure) and `Solubility` (target).
- Target: `logS = log10(S / (mol/L))`; larger values indicate higher solubility.
- The original Dataverse record declares **CC0-1.0**. The
  [TDC entry](https://tdcommons.ai/single_pred_tasks/adme/) labels its distribution
  CC BY 4.0. This project downloads the original Dataverse file and records its source.
- 9,982 original rows; 9,980 retained after two structures failed RDKit parsing.

Raw files, download source, SHA256 hashes, cleaning rules, and fixed split manifests
are recorded under `data/`. Do not manually edit raw data or regenerate splits to
improve scores.

## Setup

Development environment: Python 3.12.3. Create a project-specific environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` pins direct dependencies; `requirements-lock.txt` is the initial
full environment snapshot. Optional PyTorch dependencies are listed in
`requirements-pytorch.txt`. For a CPU installation:

```bash
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
```

## Workflow

Run scripts from this directory in numbered order. Some stages deliberately refuse
to overwrite existing splits or experiment results. If those artifacts are already
present in a checkout, inspect them instead of rerunning the protected stages.

| Script | Purpose |
|---|---|
| `00_check_environment.py` | Print versions and check RDKit |
| `01_download_and_inspect.py` | Download and inspect original data |
| `02_clean_data.py` | Validate structures/labels and canonicalize/deduplicate |
| `03_split_data.py` | Create fixed train/validation/test splits |
| `04_build_features.py` | Compute eight descriptors for train/validation |
| `05_train_baseline.py` | Fit mean baseline and random forest |
| `06_analyze_validation.py` | Plot validation errors and tabulate error ranges |
| `07_inspect_error_cases.py` | Inspect large errors and training-set fingerprint neighbors |
| `08_standardize_features.py` | Fit scaler on training features only |
| `09_train_mlp_sklearn.py` | Optional scikit-learn MLP |
| `10_train_mlp_pytorch.py` | Optional explicit PyTorch training loop |

For example:

```bash
python 00_check_environment.py
```

The input descriptors are molecular weight, calculated LogP, TPSA, hydrogen-bond
donor/acceptor counts, rotatable bond count, ring count, and heavy atom count.
Labels are never used as input features. Fingerprints are used for diagnosis only.

## Evaluation protocol

Canonical-isomeric-SMILES deduplication precedes a random 80/10/10 split with seed
42: 7,984 training, 998 validation, and 998 test samples. Split files are checked
for ID/structure overlap and recorded with hashes and software versions.

Model fitting and scaler fitting use training data only. Validation data supports
model comparison and MLP early stopping. The test set has **not been evaluated**;
it must not be used for model selection, preprocessing choices, or tuning.

## Current results

Validation results from the first fixed random-forest experiment:

| Model | RMSE (logS) | MAE (logS) | R² |
|---|---:|---:|---:|
| Training-mean baseline | 2.3403 | 1.8829 | -0.0009 |
| Random forest | 1.1554 | 0.7866 | 0.7560 |

Random-forest training RMSE is 0.6126, indicating a training/validation gap.
RMSE emphasizes large errors; MAE measures average absolute error. R² is a relative
squared-error measure, not classification accuracy. A 1-unit logS error corresponds
to a tenfold solubility difference for that prediction.

The MLP scripts are available; no MLP results are claimed here yet. Experiment
scripts record runtime versions, parameters, metrics, and validation predictions.

## Error analysis and limitations

- Validation predictions tend to overestimate low solubility and underestimate
  high solubility. Some individual errors exceed five logS units.
- The dataset includes salts, disconnected fragments and unusual-element compounds;
  they were retained rather than removed based on model performance.
- Eight descriptors cannot fully capture molecular structure, solid-state effects,
  pH, temperature, or heterogeneous measurement conditions.
- Canonical SMILES does not unify every chemically equivalent representation.
- Random splitting can place closely related structures in different sets; results
  do not establish generalization to unseen scaffolds.
- Morgan/Tanimoto neighbors help inspect coverage but do not prove equal solubility,
  identify label errors, or provide calibrated uncertainty.
- Independent test evaluation and a complete final report remain pending.

Generated environments and future model binaries are ignored by Git. Files already
tracked in earlier commits remain tracked until explicitly removed from the index.
No software license has been selected for this repository yet; the dataset license
is separate from a license for the project code.
