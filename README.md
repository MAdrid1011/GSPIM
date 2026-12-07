<h1 align="center">
GSPIM: A Temporal-Locality-Aware 4D Gaussian Splatting Accelerator<br>
with Polymorphic PIM and Multi-Frame Rendering Dataflow
</h1>

<p align="center">
Zirui Ma · Zhihua Fan · Haibin Wu · Dongrui Fan · Xiaochun Ye · Wenming Li
</p>

<p align="center">
<a href="https://madrid1011.github.io/GSPIM/"><b>Project Page</b></a> ·
<a href="https://arxiv.org/abs/2611.04804">Paper</a> ·
<a href="https://doi.org/10.5281/zenodo.21447096">Artifact</a> ·
<a href="#installation">Installation</a> ·
<a href="#data-and-models">Data &amp; Models</a> ·
<a href="#evaluation">Evaluation</a> ·
<a href="#reference-results">Reference Results</a> ·
<a href="https://github.com/MAdrid1011/GSPIM/releases/tag/checkpoints-v1.1">Checkpoints</a> ·
<a href="#documentation">Documentation</a> ·
<a href="#citation">BibTeX</a>
</p>

<p align="center">
<a href="https://madrid1011.github.io/GSPIM/"><img src="docs/assets/overview.png" alt="GSPIM overview: temporal filtering, multi-frame reuse, and near-memory execution" width="100%"></a>
</p>

GSPIM accelerates dynamic Gaussian splatting on Jetson AGX Orin by combining
Polymorphic PIM, multi-frame rendering, and overlapping GPU/PIM execution.
This repository provides the CUDA implementation, PPIM/HCF hardware source,
and evaluation pipeline for 4DGS-1K, Ex4DGS, and Anchored 4DGS across six scenes.

Visit the **[project page](https://madrid1011.github.io/GSPIM/)** for rendered
scene comparisons, an animated dataflow walkthrough, and interactive performance
plots. To reproduce the results, follow **[Installation](#installation)** →
**[Data and models](#data-and-models)** → **[Evaluation](#evaluation)**.

## Reference results

The optional AGX Orin reference package is available from
[GitHub Releases](https://github.com/MAdrid1011/GSPIM/releases/tag/reference-v1.1) and
[Zenodo](https://doi.org/10.5281/zenodo.24711454). It contains recorded measurements
for all 18 model/scene combinations. On a machine
with Python 3.11 or later, regenerate the Fig. 10 and Fig. 15 speedup charts and
Table III quality table through the same entry:

```bash
git submodule update --init third_party/Golden-Ratio
python -m pip install -e '.[report]'
python -m gspim.demo --reference /path/to/gspim-agx-orin-reference-v1.zip --out outputs/reference
```

This mode recalculates results from the recorded GPU samples, PIM schedule totals,
and per-frame quality values. It needs only the source and reference package;
CUDA, checkpoints, datasets, and trace construction are used by the hardware
evaluation below. See [Reference results](docs/reference.md) for the package
contents and calculation method.

## Installation

The AGX Orin environment uses Ubuntu 24.04 / L4T R39.2, CUDA 13.2, Python 3.12,
and PyTorch 2.14.0+cu132. With CUDA installed and Conda available, run from the
repository root:

```bash
sudo apt-get install build-essential cmake ninja-build git zstd
conda create -n gspim --override-channels -c conda-forge python=3.12 pip ffmpeg=5.1.0 -y
conda activate gspim
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -e '.[cuda]'
```

The [AGX Orin setup guide](docs/setup.md) covers the software stack, automatic
CUDA builds, and storage on an external SSD.

## Data and models

Download the four checkpoint archives from [the v1.1 release](https://github.com/MAdrid1011/GSPIM/releases/tag/checkpoints-v1.1)
and extract them at the repository root to populate `checkpoints/`. They contain
all 18 model/scene combinations;
[Data preparation](docs/data.md#checkpoints) lists the files and extraction commands.

Preparation downloads Coffee Martini, Cook Spinach, Sear Steak, and Flame Steak.
Obtain Dance3 from [Mobile-Stage](https://docs.google.com/forms/d/e/1FAIpQLSeEbjuTV7w0lfryl-9FPX1VteuPGkbqjDvxXebY02Tm6BMejQ/viewform?usp=sf_link)
and Actor1_4 from [ENeRF-Outdoor](https://docs.google.com/forms/d/e/1FAIpQLSeFAgcnJEDYEaco4vA2QsD-bM8V8CRFuiR0QWbi_3uXmXtUKg/viewform?usp=sf_link).
Place `dance3_libx265.tar.gz` and `actor1_4_libx265.tar.gz` in
`~/.cache/gspim/downloads/`, or `<cache>/downloads/` when using `--cache`.

## Evaluation

Prepare the inputs and evaluate all 18 combinations through the main entry:

```bash
python -m gspim.demo --prepare
python -m gspim.demo
```

For efficient execution and lower trace-storage requirements, the default run
uses 10 frames per scene, with 100 warmup windows and four measurement
repetitions. The paper evaluates 300-frame sequences, with 200 frames for
Actor1_4. The reference tolerance is ±5% for the geometric-mean speedups
across all 18 combinations. Individual scene values vary with the evaluated
frame range and GPU operating conditions.

Generate the full-sequence quality table with:

```bash
python -m gspim.demo --frames 300 --out outputs/quality
```

The terminal displays stage progress and the four speedups as each combination
finishes. [Running](docs/running.md) describes frame selection, cache reuse,
and evaluation of individual models and scenes.

## Results

| Output | Contents |
| --- | --- |
| `outputs/verification.md` | Speedup and PSNR/SSIM tables for all combinations |
| `outputs/performance.{png,pdf}` | Dataflow and Full GSPIM speedups |
| `outputs/ablation.{png,pdf}` | Dataflow, PIM-only, Serial, and Full GSPIM speedups |
| `outputs/<model>/<scene>/summary.md` | Results for one model and scene |

Use `--cache /path/to/ssd/cache` and `--out /path/to/ssd/results` to keep build
files, traces, and results on an external disk. Model labels in figures are
`1K`, `Ex`, and `Anch.`.

## Documentation

| Guide | Contents |
| --- | --- |
| [Reference results](docs/reference.md) | Regenerate tables and charts from recorded AGX Orin measurements |
| [Setup](docs/setup.md) · [Data](docs/data.md) · [Running](docs/running.md) | AGX Orin installation, inputs, and evaluation |
| [Workloads](docs/workloads.md) · [GPU dataflow](docs/dataflow.md) | Model representations and CUDA rendering |
| [Architecture](docs/architecture.md) · [Runtime](docs/runtime.md) | PPIM/HCF hardware and GPU/PIM scheduling |

Rendering and scheduling live in `gspim/`, checkpoint adapters in `integrations/`,
training source in `gspim/training/`, and RTL in `hardware/`. Independent algorithm
references and functional checks are in `reference_model/` and `tests/`.

## Citation

If you use GSPIM in your research, please cite the paper:

```bibtex
@inproceedings{ma2027gspim,
  title     = {GSPIM: A Temporal-Locality-Aware 4D Gaussian Splatting
               Accelerator with Polymorphic PIM and Multi-Frame Rendering Dataflow},
  author    = {Zirui Ma and Zhihua Fan and Haibin Wu and Dongrui Fan
               and Xiaochun Ye and Wenming Li},
  booktitle = {IEEE International Symposium on High-Performance Computer Architecture (HPCA)},
  year      = {2027},
  eprint    = {2611.04804},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2611.04804}
}
```

## Acknowledgments

GSPIM builds on [gsplat](https://github.com/nerfstudio-project/gsplat),
[original 4DGS](https://github.com/LogosIntelligenceLab/4d-gaussian-splatting),
[Ex4DGS](https://github.com/juno181/Ex4DGS), and
[Ramulator2](https://github.com/CMU-SAFARI/ramulator2).
See [LICENSE](LICENSE) and [Third-party notices](LICENSES/THIRD_PARTY.md).
