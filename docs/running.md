# Running

To regenerate reports from the optional AGX Orin reference package, follow
[Reference results](reference.md). The commands below collect new measurements
on AGX Orin.

## Evaluate the workloads

Prepare the inputs and evaluate all 18 model/scene combinations:

```bash
python -m gspim.demo --prepare
python -m gspim.demo
```

For efficient execution and lower trace-storage requirements, the default uses
10 consecutive held-out frames, 100 warmup windows, and four repetitions.
The paper evaluates 300-frame sequences, with 200 frames for Actor1_4. The
reference tolerance is ±5% for the geometric-mean speedups across all 18
combinations. Individual scene values vary with the evaluated frame range
and GPU operating conditions.

Use the same entry for one model or scene:

```bash
python -m gspim.demo --workload ex4dgs --scene sear_steak
python -m gspim.demo --workload 4dgs1k
```

The workload names are `4dgs1k`, `ex4dgs`, and `anchored`. Omitting a selector
includes all models or scenes. Selectors also apply to preparation.

## Full-sequence quality

```bash
python -m gspim.demo --frames 300 --out outputs/quality
```

PSNR and SSIM average the requested held-out frames. Five scenes contain 300
frames, and Actor1_4 contains 200. The report lists the evaluated frame count
for every model and scene.

| Evaluation | Standard run | `--frames 300` |
| --- | --- | --- |
| GPU measurements | First 10 frames | Full available sequence |
| PSNR / SSIM | First 10 frames (preview) | Full available sequence (Table III) |
| PIM trace and schedule | First 10 frames | 10-frame trace validation |

The full-sequence quality pass validates the compact 10-frame traces against
current rendering and writes the quality tables. PIM scheduling and speedup
charts belong to the 10-frame performance run. Runs with `--frames` greater
than 10 also produce quality tables. Reusing an output directory for quality
removes the four generated performance and ablation plot files from that directory.
PIM selection and data reorganization preserve the Dataflow images, so Full
PSNR/SSIM uses the Dataflow rendering.

## Timing and progress

Baseline and Dataflow measurement order alternates across repetitions. CUDA
events measure rendering after warmup; input loading, compilation, image decoding,
and quality evaluation take place outside this interval. Speedups use per-frame
GPU measurements and per-frame PIM schedule times.

The terminal shows the current model and scene, trace preparation, CUDA warmup,
measurement progress, quality frame counts, and PIM scheduling. Each completed
performance combination prints Dataflow, PIM-only, Serial, and Full speedups.
Quality combinations print their frame count, PSNR, and SSIM.

Traces are associated with the inputs, device, and recording implementation;
schedules are associated with the trace and scheduler. Matching traces and
schedules are reused, while GPU measurements and quality are collected on every
run. Compilation products, raw measurements, and reusable traces stay in the
external cache.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--reference` | Unset | Recalculate reports from a reference ZIP or extracted directory |
| `--frames` | 10 | First consecutive held-out frames, from 2 through 300 |
| `--repeats` | 4 | Measurement repetitions |
| `--warmup` | 100 | Warmup windows |
| `--checkpoint` | Manifest path | Checkpoint override for one combination |
| `--images` | Manifest path | Held-out images override for one combination |
| `--cache` | `~/.cache/gspim/` | External download, build, trace, schedule and measurement cache |
| `--out` | `outputs/` | Report destination |

For multiple combinations, outputs are grouped by model and scene. For a single
combination, an explicit `--out` is used directly. Repeating an output path
refreshes its reports. The [AGX Orin setup guide](setup.md#external-storage)
shows how to place inputs, caches, and results on an external SSD.

## Results

For the default 10-frame performance run, `verification.md` contains the four
speedups (with a geometric-mean summary row across all combinations) and a
10-frame quality preview; `performance.{png,pdf}` and `ablation.{png,pdf}`
contain normalized speedups (abbreviating 4DGS-1K as `1K`). For `--frames 300`,
`verification.md` contains the full-sequence Baseline/Dataflow/Full quality
table and max scene-mean PSNR/SSIM drop summary. Each combination also has a
`summary.md`.
