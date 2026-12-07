# Reference results

The [reference release](https://github.com/MAdrid1011/GSPIM/releases/tag/reference-v1.2)
provides the measurements from a complete AGX Orin evaluation of the source in
[Zenodo record 21447096](https://zenodo.org/records/21447096), commit
`ef5191b86f325c943af220b74e8a3f4fcb33e232`. It covers three models and six scenes.
GPU durations are measured on AGX Orin; PIM durations are produced by the
repository's scheduling simulator.

The reference data and report-reproduction source are also archived at
[Zenodo, DOI 10.5281/zenodo.24711454](https://doi.org/10.5281/zenodo.24711454).

## Regenerate the report

Use Python 3.11 or later. From the repository root, initialize the plotting
submodule and install the reporting dependencies:

```bash
git submodule update --init third_party/Golden-Ratio
python -m pip install -e '.[report]'
```

Download `gspim-agx-orin-reference-v1.zip` and its `.sha256` file from the
reference release. In the download directory, verify the archive:

```bash
sha256sum -c gspim-agx-orin-reference-v1.zip.sha256
```

From the repository root, run:

```bash
python -m gspim.demo --reference /path/to/gspim-agx-orin-reference-v1.zip --out outputs/reference
```

An extracted package directory is also accepted. `--workload` and `--scene`
select individual combinations using the names in [Running](running.md).
The command verifies the package checksums, recalculates the speedups and
quality means, and generates `verification.md`, per-combination `summary.md`
files, `performance.{png,pdf}`, and `ablation.{png,pdf}`. Reports identify their
source as recorded AGX Orin measurements. The plotting functions are shared
with the hardware evaluation.

This mode runs on the CPU with the reporting dependencies. It uses the recorded
GPU samples and PIM schedule totals. You can also run the CPU-only functional
test suite (`python -m pip install -e '.[test]' && pytest`) to verify the PPIM
interpreter, HCF compaction, multi-frame dataflow, and runtime scheduling
invariants without CUDA. Fresh GPU measurements, rendering, and PIM simulation
use the [AGX Orin evaluation workflow](running.md). The documented CUDA setup
and hardware evaluation have been tested on AGX Orin.

## Data and calculations

| Result | Recorded inputs |
| --- | --- |
| Fig. 10 | Baseline and Dataflow GPU samples; Full PIM schedule totals |
| Fig. 15 | The same GPU samples; PIM-only, Serial, and Full schedule totals |
| Table III | Baseline and Dataflow per-frame PSNR/SSIM over the full sequences |

For efficient execution and lower storage use, performance records cover the
first 10 held-out frames, with 100 warmup windows and four repetitions. Quality
covers 300 frames per scene and 200 for Actor1_4, totaling 5,100 frames over the
18 combinations. Full uses the Dataflow rendering, as in the hardware workflow.

Each GPU duration sample is the total time for the recorded sequence. Its
arithmetic mean divided by the frame count gives the GPU time per frame.
Dataflow speedup divides the Baseline time by the Dataflow time. PIM-only,
Serial, and Full speedups divide the Baseline time per frame by the corresponding
PIM schedule total divided by its trace frame count. PSNR and SSIM are arithmetic
means of the recorded per-frame values.

The reference command derives all 72 speedups and 108 quality means from those
inputs and checks them against the packaged summaries. The reports contain
speedups and quality values; timing samples remain in the data package.

## Package contents

| File | Contents |
| --- | --- |
| `reference.json` | Model/scene index, GPU samples, schedule totals, and result summaries |
| `raw/performance/` | Original 10-frame measurement records |
| `raw/quality/` | Original full-sequence records with per-frame PSNR/SSIM |
| `results/` | Recorded report and charts |
| `environment.json` | AGX Orin software versions and power mode |
| `provenance.json` | Evaluated source revision, run commands, dates, and record hashes |
| `source-sha256.json` | File hashes of the evaluated source archive |
| `SHA256SUMS` | Package file integrity checks |

Raw-record exports replace local trace paths with the original filenames and
preserve all numerical measurements. Trace hashes identify the captures used by
each schedule. The reference package contains the recorded schedule totals;
trace binaries and checkpoint archives are separate evaluation inputs.
