# GSPIM project page

The project page is published at <https://madrid1011.github.io/GSPIM/>.
It is a buildless HTML/CSS/JavaScript site in `docs/`. The Pages workflow publishes
this directory when changes reach `master`.

Preserve the existing GSPIM visual design, section layout, colors, and interactive
components. Use conventional paper section titles, including Abstract, Dataflow
and Architecture, Qualitative Visualization, Quantitative Comparison, Artifact,
and BibTeX. Do not add acceptance banners, promotional headings, numbered section
kickers, oversized metric cards, or small-print clarification blocks.

## Content and results

- `index.html` contains the paper title, authors, links, explanatory text, and citation.
- `site.js` contains the 18 scene/model ablation rows and the six 4DGS-1K quality rows.
  Dataflow, PIM-only, Serial, and Full are kept in that order. The paper reports
  5.36× speedup,
  4.99× system energy efficiency, and 0.006 dB maximum scene-level PSNR difference.
- `media/architecture.svg`, `pipeline.svg`, and `energy.svg` are the current paper figures.
- `dataflow.js` provides a separate animated process for each of the five stages:
  activity selection and compaction, shared-input generation, depth classification,
  sorting/merging/batching, and DRAM double buffering. It loops the internal steps
  of the selected stage and supports pause and single-step controls. Its window
  control selects two to five illustrative frames. This is a process illustration,
  not a rendering pipeline running in the browser.
- Results are presented as model-selectable charts, without an expanded data table.

## Rendered videos

The videos were exported on AGX Orin from the existing 4DGS-1K checkpoints and
held-out cameras through `CUDAPipeline.baseline()` and `CUDAPipeline.dataflow()`.
All six complete sequences are included: 300 frames per scene, except Actor1_4
with 200 frames, totaling 1,700 frames. The adaptive windows are those in the
existing full-sequence quality records. Every uncompressed dataflow RGB frame
was checked against its recorded SHA256 before preview encoding.

`media/provenance.json` records the rendering revision, resolutions, windows,
frame hashes, and full-sequence quality metrics. The Baseline and GSPIM halves
are encoded in one video, so both sides always refer to the same source frame.
The browser draws the two halves through a movable divider on one canvas.

GSPIM uses the dataflow image path. PPIM/HCF changes data movement and scheduling;
the videos show rendered image content, while the performance plots report the
paper's GPU–PIM evaluation. Playback is 30 fps for both sides.

Preview preparation clips RGB to [0,1], rounds to 8-bit RGB, and resizes each side
to a maximum width of 960 pixels using Lanczos. Intermediate frames use JPEG
quality 97 with no chroma subsampling. Web videos use H.264 CRF 17, yuv420p,
30 fps, and fast-start metadata. There is no image enhancement or audio.
Reported PSNR/SSIM values come from the original full-resolution evaluation,
before preview encoding. Raw model checkpoints and source videos remain outside
the website.

Scene sources and preparation are documented in [Data preparation](data.md).
The scene imagery originates from Neural 3D Video, Mobile-Stage, and
ENeRF-Outdoor; source dataset terms continue to apply.

## Local preview

From the repository root:

```bash
python3 -m http.server 8766 --bind 127.0.0.1 --directory docs
```

Open <http://127.0.0.1:8766/>. Check scene changes, playback/pause, frame seeking,
the comparison divider, stage selection, the two-to-five-frame control, model
selection, and citation copying. Also check a narrow mobile viewport. The site
respects reduced-motion preferences and pauses video outside the visible region.

Keep the personal homepage's GSPIM entry linked to this page. Only display
artifact-evaluation badges after they have actually been awarded.
