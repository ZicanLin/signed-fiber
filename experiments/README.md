# Paper experiments

We edited six photos under three settings per editor. Each count shows how often
the output matched the edit on the original photo byte for byte.

| Editor | Signed outputs identical | Matched controls identical |
| :--- | ---: | ---: |
| InstructPix2Pix | 18/18 | 0/18 |
| LEDITS++ | 18/18 | 0/18 |
| SDXL Inpaint | 18/18 | 0/18 |
| **All** | **54/54** | **0/54** |

## Code

- **RQ1. Watermark baselines** · [VINE-R and Robust-Wide](baselines/edit.py), [TrustMark-Q](trustmark/edit.py), [signed PNG](../fiber/png.py)
- **RQ2. Paired edits** · [Matched control](controls.py), [editor settings](causal.py), [native images](native.py)
- **RQ3. Capacity** · [Embedding success](capacity.py)
- **RQ4. Preprocessing, transport, and histories** · [Nine transforms](contracts.py), [file formats](controls.py), [edit chains](history.py)

## README figure

Run these commands from the repository root after installing the [demo requirements](../requirements.txt). The plot and [notebook](../one_bit.ipynb) also use Matplotlib.

```sh
python demo.py
python -m pip install matplotlib
python -m experiments.plot_changes
```

The [plot](plot_changes.py) reads the masks in `runs/demo/` and writes `runs/demo/changes.png`.

## CPU checks

The CPU checks use synthetic images.

```sh
python -m pip install -r experiments/requirements.txt
python -m experiments.checks causal_stress --output runs/checks/causal
python -m experiments.checks contracts --output runs/checks/contracts
```

Other checks include `external_scale`, `native_scale`, `native_editor` and `history`.
Each run writes `PREFLIGHT_RESULTS.json` to a new directory.

```sh
python -m unittest discover -s tests
```

## Capacity and preprocessing

The commands below use the source datasets and the original 240-image manifest
(`data/population.jsonl`), both external to this repository. [Split checks](freeze.py)
compare each new panel with earlier ones.

### External images

256 images per source.

```sh
root=runs/external_scale
mkdir -p "$root"
python -m experiments.make_external \
    --coco data/coco/val2017 --openimages data/openimages/validation \
    --synthbuster data/synthbuster/real --old-population data/population.jsonl \
    --output "$root/EXTERNAL_POPULATION.jsonl" \
    --summary "$root/EXTERNAL_POPULATION_SUMMARY.json"
python -m experiments.launch external_scale --root "$root" --split DEVELOPMENT
```

### Native images

96 images per source, at least 1024 pixels on each side. The input archives are
`FLUX1-dev.zip`, `Imagen3.zip` and `SDXL.zip` under `data/aigibench/`.

```sh
root=runs/native_scale
mkdir -p "$root"
python -m experiments.make_native \
    --archives data/aigibench --old-population data/population.jsonl \
    --external-population runs/external_scale/EXTERNAL_POPULATION.jsonl \
    --output "$root/NATIVE_HIRES_POPULATION.jsonl" \
    --summary "$root/NATIVE_HIRES_POPULATION_SUMMARY.json"
python -m experiments.launch native_scale --root "$root" --split DEVELOPMENT
```

### Preprocessing transforms

```sh
python -m experiments.launch contracts --root runs/contracts \
    --population data/population.jsonl --split DEVELOPMENT \
    --frozen-contracts runs/checks/contracts/PREFLIGHT_RESULTS.json
```

### Splits

`--split TEST` requires a successful development run. Omitting `--split` runs
both splits in a fresh directory and writes `final/FINAL_RESULTS.json`.
This mode requires `--preregistration path/to/PREREGISTRATION.md`.

The launcher uses file locking on Linux or macOS. Capacity runs use two
processes with 12 workers each. `python -m experiments.freeze --help` lists
the options for recording code and input versions. It expects matching CPU
checks in `preflight_first` and `preflight_second`. [Run IDs](protocol.py)
determine the random seeds.

## Paired edits

Requirements include two CUDA devices, PyTorch, torchvision, pandas, editor
weights (`--editor-cache`) and the original `retrace` backend (`--retrace-src`).
The external backend provides `counterfactual_replay.ReplayEvent`,
`data_schema.OperationCategory`, `editors.PINNED_EDITORS` and `editors.make_editor`.

```sh
python -m experiments.launch causal_stress --root runs/causal --split DEVELOPMENT \
    --manifest runs/external_scale/EXTERNAL_POPULATION.jsonl \
    --retrace-src "$RETRACE_SRC" --editor-cache "$EDITOR_CACHE"
```

`native_editor` takes the native manifest. `history` takes
`--population data/population.jsonl` in place of `--manifest`.

### Published watermarking methods

The `official_carrier` stage combines three editor families. It takes the same
population and editor arguments as `history`, plus `--preregistration`,
`--source` and `--cache`.

- The source directory contains `ACQUISITION_MANIFEST.json`, [VINE](https://github.com/Shilin-LU/VINE)
  in `vendor/VINE` and [Robust-Wide](https://github.com/hurunyi/Robust-Wide)
  in `vendor/Robust-Wide`. [Carrier generation](baselines/carriers.py) checks
  the upstream revisions, snapshot paths and model files.
- The cache contains `resolved_models/vine_r_encoder`, `resolved_models/vine_r_decoder`,
  `vine_runtime` and `robust_wide_checkpoint`.

[TrustMark-Q](https://github.com/adobe/trustmark) reuses the test controls.
Both stages below take `--trustmark-python` pointing to the upstream Python directory.

- `experiments.trustmark.carriers` takes `--source-events` pointing to `test_carriers`.
- `experiments.trustmark.edit` takes `--frozen-reference` pointing to the official
  run root. Each editor family writes to a directory named after the family.

`experiments.trustmark.aggregate` combines the per-family results.
