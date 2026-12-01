"""Recalculate reports from recorded AGX Orin measurements."""

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from statistics import mean
import zipfile

from integrations.manifest import SCENES, SCENE_FRAMES


@contextmanager
def _package(path):
    path = Path(path).resolve()
    if path.is_dir():
        def read(name):
            target = (path / name).resolve()
            if path not in target.parents:
                raise ValueError(f"invalid package path: {name}")
            return target.read_bytes()
        yield read
    else:
        with zipfile.ZipFile(path) as archive:
            manifests = [name for name in archive.namelist()
                         if PurePosixPath(name).name == 'SHA256SUMS']
            if len(manifests) != 1:
                raise ValueError("expected one SHA256SUMS in the reference ZIP")
            prefix = manifests[0][:-len('SHA256SUMS')]
            yield lambda name: archive.read(prefix + name)


def _same(actual, expected, name):
    if not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-11):
        raise ValueError(f"inconsistent reference value: {name}")


def load_reference(path):
    """Verify the package and derive every table value from recorded samples."""
    with _package(path) as read:
        checked = {}
        for line in read('SHA256SUMS').decode('utf-8').splitlines():
            digest, name = line.split('  ', 1)
            if name in checked:
                raise ValueError(f"duplicate checksum entry: {name}")
            content = read(name)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"SHA256 mismatch: {name}")
            checked[name] = content

    def document(name):
        return json.loads(checked[name])

    reference = document('reference.json')
    if reference['schema_version'] != 1:
        raise ValueError("unsupported reference schema")
    models = {'4dgs1k': 'explicit4d', 'ex4dgs': 'ex4dgs', 'anchored': 'anchored'}
    expected = {(model, scene) for model in models for scene in SCENES}
    seen, rows = set(), []
    for entry in reference['combinations']:
        identity = (entry['model'], entry['scene'])
        if identity not in expected or identity in seen:
            raise ValueError(f"unexpected or duplicate combination: {identity}")
        seen.add(identity)
        performance = entry['performance']
        quality = entry['quality']
        gpu = document(entry['raw_performance'])
        images = document(entry['raw_quality'])
        workload = models[entry['model']]
        for record in (gpu, images):
            if (record['workload'], record['scene']) != (workload, entry['scene']):
                raise ValueError(f"raw record identity mismatch: {identity}")
        frames = performance['frames']
        if frames != gpu['frames'] or frames != reference['performance_frames'] or frames <= 0:
            raise ValueError(f"inconsistent performance frame count: {identity}")
        durations = {}
        for mode in ('baseline', 'dataflow'):
            samples = gpu['duration_samples_ms'][mode]
            if (len(samples) != gpu['repeats'] or gpu['repeats'] != performance['repeats'] or
                    not samples or any(not math.isfinite(v) or v <= 0 for v in samples)):
                raise ValueError(f"invalid GPU samples: {identity}/{mode}")
            durations[mode] = mean(samples) / frames
        row = dict(workload=workload, scene=entry['scene'], frames=frames,
                   gpu_speedup=durations['baseline'] / durations['dataflow'])
        for schedule, key in (('pim_only', 'pim_speedup'),
                              ('serial', 'pim_dataflow_speedup'), ('full', 'full_speedup')):
            timing = performance['pim_schedules'][schedule]
            if (timing['trace_frames'] != frames or not math.isfinite(timing['total_ms']) or
                    timing['total_ms'] <= 0):
                raise ValueError(f"invalid PIM timing: {identity}/{schedule}")
            row[key] = durations['baseline'] / (timing['total_ms'] / timing['trace_frames'])
        for key in ('gpu_speedup', 'pim_speedup', 'pim_dataflow_speedup', 'full_speedup'):
            _same(row[key], performance['speedups'][key], key)
            _same(row[key], gpu['result'][key], key)
        row['quality_frames'] = quality['frames']
        if quality['frames'] != images['frames'] or images['frames'] != SCENE_FRAMES[entry['scene']]:
            raise ValueError(f"inconsistent quality frame count: {identity}")
        for mode in ('baseline', 'dataflow', 'full'):
            samples = images['quality_samples']['dataflow' if mode == 'full' else mode]
            if len(samples) != quality['frames']:
                raise ValueError(f"missing quality samples: {identity}/{mode}")
            for column, metric in enumerate(('psnr', 'ssim')):
                key = f'{metric}_{mode}'
                row[key] = mean(sample[column] for sample in samples)
                _same(row[key], quality['means'][key], key)
                _same(row[key], images['result'][key], key)
        rows.append(row)
    if seen != expected or sum(row['quality_frames'] for row in rows) != reference['quality_frame_total']:
        raise ValueError("incomplete reference coverage")
    source = ("Recalculated from recorded AGX Orin measurements. Speedups use 10 frames per "
              "combination; quality uses 300 frames per scene and 200 for Actor1_4. "
              "GPU timings and PIM schedule totals come from the reference package.")
    return rows, source
