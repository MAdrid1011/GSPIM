"""Unit tests for verification report formatting and frame-scope safeguards."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gspim.demo import _geomean, _write_report, _write_verification


def _sample_row(workload: str, scene: str, *, frames: int = 10, matched_pim: bool = True,
                psnr_base: float = 30.0, psnr_df: float = 29.995,
                ssim_base: float = 0.9500, ssim_df: float = 0.9499) -> dict:
    return {
        "workload": workload,
        "scene": scene,
        "frames": frames,
        "gpu_speedup": 2.0 if workload == "explicit4d" else 3.0,
        "pim_speedup": (3.0 if workload == "explicit4d" else 4.0) if matched_pim else None,
        "pim_dataflow_speedup": (4.0 if workload == "explicit4d" else 5.0) if matched_pim else None,
        "full_speedup": (5.0 if workload == "explicit4d" else 6.0) if matched_pim else None,
        "psnr_baseline": psnr_base,
        "psnr_dataflow": psnr_df,
        "psnr_full": psnr_df,
        "ssim_baseline": ssim_base,
        "ssim_dataflow": ssim_df,
        "ssim_full": ssim_df,
    }


class ReportingTests(unittest.TestCase):
    def test_ten_frame_report_includes_geomean_and_preview_notice(self) -> None:
        rows = [
            _sample_row("explicit4d", "dance3", frames=10, psnr_base=30.0, psnr_df=29.994),
            _sample_row("anchored", "actor1_4", frames=10, psnr_base=28.0, psnr_df=28.0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "verification.md"
            _write_report(rows, dest, plots=False)
            text = dest.read_text(encoding="utf-8")
        self.assertIn("## Speedup (10-frame evaluation)", text)
        self.assertIn("| **Geometric Mean** | **All (2)** |", text)
        self.assertIn(f"**{_geomean([2.0, 3.0]):.4f}**", text)
        self.assertIn(f"**{_geomean([5.0, 6.0]):.4f}**", text)
        self.assertIn("Quality preview. Use `--frames 300` for Table III.", text)
        self.assertIn("0.006 dB PSNR", text)

    def test_full_sequence_quality_report_omits_mismatched_pim_speedups_and_plots(self) -> None:
        rows = [
            _sample_row("explicit4d", "dance3", frames=300, matched_pim=False,
                        psnr_base=29.226, psnr_df=29.224, ssim_base=0.9063, ssim_df=0.9063),
            _sample_row("anchored", "actor1_4", frames=200, matched_pim=False,
                        psnr_base=27.334, psnr_df=27.334, ssim_base=0.8207, ssim_df=0.8207),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in ("performance.png", "performance.pdf", "ablation.png", "ablation.pdf"):
                (out / name).write_bytes(b"previous performance run")
            (out / "notes.md").write_text("keep", encoding="utf-8")
            with patch("gspim.demo._write_plots") as plot_mock:
                _write_verification(rows, out)
                plot_mock.assert_not_called()
            self.assertEqual({path.name for path in out.iterdir()}, {"notes.md", "verification.md"})
            text = (out / "verification.md").read_text(encoding="utf-8")
        self.assertNotIn("## Speedup", text)
        self.assertNotIn("performance.png", text)
        self.assertNotIn("ablation.png", text)
        self.assertIn("Quality evaluation (500 frames)", text)
        self.assertIn("Evaluated frames: 500.", text)
        self.assertIn("0.002 dB PSNR", text)


if __name__ == "__main__":
    unittest.main()
