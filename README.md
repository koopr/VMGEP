# VMGEP: multi-trait genotype-by-environment prediction in rice

Rice yield depends on both genotype and environment, yet most genomic-selection models use markers alone and treat the environment as noise. VMGEP-RMZ is a rice-specific foundation model that takes a variety's genotype and daily weather at a target site and predicts nine agronomic traits. It was trained on 2016-2024 trials across 16 ecological zones, 216 sites, 1,399 environments and 249 varieties in China, and tested on 259 indica hybrids from an independent breeding programme grown in 317 environments.

VMGEP-RMZ is available on the online platform (http://user.ebreed.cn:9992/scb/#/model/modelVmgep). This repository contains the model framework code, a training script and a simple inference utility.

## Model framework

![VMGEP framework](assets/fig2_architecture.png)

VMGEP encodes genotypes with a VAE and daily weather (11 variables over 366 days) with 12 monthly patches. The two representations are concatenated and passed through a dense mixture of experts with separate genotype and environment gates; the gate intermediates feed zone classifiers, and nine trait-independent GxE cross-attention heads add one residual per trait. Training optimises phenotype error together with genotype reconstruction, a KL term, zone classification and a yield-ranking objective.

- **Genotype branch:** SNP dosages go through a VAE encoder with a reconstruction loss and a KL warmup.
- **Environment branch:** monthly weather patches are embedded and attention-pooled.
- **Mixture of experts:** four genotype experts and four environment experts are combined with softmax weights over all experts; a prototype gate and a zone gate produce the routing weights.
- **Output heads:** nine trait-specific GxE heads, a joint nine-trait output head, zone (7 classes) and population (6 classes) classifiers, and a ListNet loss on yield.

| Abbreviation | Trait | Unit |
| --- | --- | --- |
| DFF | Days to full flowering | days |
| PH | Plant height | cm |
| EP | Effective panicles | panicles per plant |
| GP | Growth period | days |
| FGP | Filled grains per panicle | grains per panicle |
| TGP | Total grains per panicle | grains per panicle |
| TGW | Thousand-grain weight | g |
| PL | Panicle length | cm |
| YLD | Yield | kg/mu |

The platform result table uses these abbreviations. Default hyperparameters are in `src/vmgep/models/vmgep_core.py` (`DEFAULT_CONFIG`).

## Online platform

VMGEP-RMZ runs on the online platform (http://user.ebreed.cn:9992/scb/#/model/modelVmgep), which allows seed companies to simulate and evaluate multi-year, multi-site phenotypes from the genotypes of parents or varieties alone. Sign in, choose target sites and years, and upload a tab- or comma-separated genotype file: the first column is the variety ID and the remaining 16,946 columns are `0`/`1`/`2` dosages in the released marker order (IRGSP-1.0 rice45, <https://jun2026-plants.ensembl.org>). The marker table can be downloaded from the platform or taken from `data/snp_reference.csv` in this repository. Results give nine trait predictions per variety and environment and can be exported as CSV. They are simulations to guide trial design and candidate shortlisting, not a substitute for official multi-environment trials or variety registration.

## Repository layout

```
assets/              model framework figure
data/snp_reference.csv  16,946-marker reference table
demo/data/           ten-row demo dataset
src/vmgep/
  settings.py        trait order, data path and validation fraction
  data.py            phenotype, SNP and weather loading
  splits.py          inner validation split
  models/
    vmgep_core.py    network and training loop
    vmgep.py         model wrapper
    vmgep_yield.py   Yield-only variant
    base.py          adapter interfaces
scripts/
  train_rmz.py       train the model
  rmz_infer.py       load a checkpoint and predict
requirements.txt
```

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

Run the commands below from the repository root; the scripts add `src` to the import path themselves.

## Data

The full input data are not included; `demo/data/` provides a ten-row synthetic example. Set `VMGEP_DATA_DIR` to a directory with the following files:

| File | Content |
| --- | --- |
| `pheno/merged_phenotype_panel.csv` | phenotype and metadata table with source, sample ID, maternal ID, paternal ID, `Year_Location`, standard zone group and the nine traits |
| `raw/mz_snp_matrix.txt` | MZ SNP dosage matrix, tab-separated with sample IDs in the first column |
| `raw/lp_snp_matrix.txt` | LP SNP dosage matrix |
| `raw/sample_alias_map.txt` | sample alias mapping |
| `processed/environment_daily_byvar_standardized.csv` | standardized daily weather, 11 variables x 366 days per location |

Genotype columns follow the marker order of `data/snp_reference.csv`: 16,946 markers with columns `snp_index`, `chrom`, `pos`, `snp_id`, `allele1` and `allele2`. The released weights expect this marker set; the ten-row demo uses 64 synthetic markers and only checks that the code runs.

## Demo data

`demo/data/` holds a ten-row synthetic dataset (7 MZ rows and 3 LP rows, 3 locations, 64 markers) in the same layout as the input described above. Run training on it directly:

```bash
VMGEP_DATA_DIR=demo/data python scripts/train_rmz.py --epochs 2 --threads 2 --min-n 3 --min-va 1 --out demo_out --tag vmgep_demo
```

On Windows use `set VMGEP_DATA_DIR=demo/data` in the command prompt or `$env:VMGEP_DATA_DIR="demo/data"` in PowerShell. The run writes `demo_out/vmgep_demo.pt`, which can be loaded with `load_rmz` in the inference example below. The demo values are random and only meant for checking that the code runs.

## Model weights

The trained checkpoint `vmgep_rmz_s42.pt` (seed 42, 116 MB) and its metadata `vmgep_rmz_s42_meta.json` are attached to the release <https://github.com/koopr/VMGEP/releases/tag/model-rmz-s42>. GitHub rejects files larger than 100 MB in a repository, so the checkpoint is distributed as a release asset rather than committed. Download it and pass the path to `load_rmz` as shown under Inference.

## Training

```bash
python scripts/train_rmz.py --epochs 40 --seed 42 --out weights
```

The script fits the model on all MZ rows and holds out a seeded 15% of `Year_Location` groups for early stopping. It writes `weights/vmgep_rmz_s42.pt` together with `weights/vmgep_rmz_s42_meta.json`.

| Argument | Default | Meaning |
| --- | --- | --- |
| `--epochs` | `40` | Maximum epochs |
| `--seed` | `42` | Random seed and inner split |
| `--threads` | `8` | CPU threads |
| `--device` | `cpu` | `cpu` or `cuda` |
| `--out` | required | Output directory |
| `--tag` | `vmgep_rmz_s42` | Output name stem |
| `--min-n` | `50` | Minimum training rows per trait |
| `--min-va` | `5` | Minimum validation rows per trait |

The checkpoint stores the network weights, the constructor arguments, the target scaling and the fitted trait mask.

## Inference

```python
from scripts.rmz_infer import load_rmz, predict

model = load_rmz("weights/vmgep_rmz_s42.pt")
pred = predict(model, G, E, rows)
```

`G` has shape `(n, n_markers)` with SNP dosages in the order of `data/snp_reference.csv` (16,946 markers for the released weights), `E` has shape `(n, 366, 11)` with daily weather and `rows` are the row indices to predict. The result has shape `(len(rows), 9)`; traits that were not fitted are `NaN`.

## License

Code and documentation are MIT licensed (`LICENSE`). The data are not covered by this license.
