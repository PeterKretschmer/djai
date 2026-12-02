"""Write each track's instrumental with an instrumental-trained model (D40).

OFFLINE, GPU, about 30 s a track. Runs in the separator's own environment,
not djai's: ``.sepvenv\\Scripts\\python -m djai.inst_sep [title prefix ...]``
(no titles: every track with stems). ``--force`` redoes a track.

Why: a deck "without vocals" played the original minus the vocals stem, and
whatever the vocal stem missed was left behind as a ghost -- "watery", with
HDemucs and with a MelBand-RoFormer vocal alike. The instrumental this model
writes itself was the one the operator heard as clean on both test tracks
(clips 7, 2026-11-02; Inst V2 was watery on Promiscuous).

The track is decoded exactly as :func:`djai.stems.precompute` decodes it, so
the file lines up with the original sample for sample, and stored at the
file's level times its own headroom gain, as the stems are.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from djai import stems
from djai.analysis import load_crate

MODEL = "melband_roformer_inst_v1e.ckpt"


def separate_all(titles: list[str], cache_dir: Path, force: bool = False) -> None:
    from audio_separator.separator import Separator  # the separator venv only

    # audio-separator calls ffmpeg; the venv carries one beside python.exe.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    crate = load_crate(cache_dir)
    todo = [t for t in crate if not titles or any(t.title.startswith(x) for x in titles)]
    sep = None
    with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
        work = Path(tmp)
        for an in todo:
            manifest = stems.cached(an.track_id, cache_dir)
            if manifest is None:
                print(f"skip {an.title}: no stems")
                continue
            folder = stems.stems_dir(an.track_id, cache_dir)
            if not force and "instrumental" in manifest.get("stems", {}) \
                    and (folder / stems.INSTRUMENTAL_FILE).is_file():
                continue
            audio, sr = sf.read(an.path, dtype="float32", always_2d=True)
            if audio.shape[1] == 1:
                audio = np.repeat(audio, stems.CHANNELS, axis=1)
            audio = audio[:, :stems.CHANNELS]
            src = work / f"{an.track_id}.wav"
            sf.write(str(src), audio, sr, subtype="FLOAT")
            if sep is None:
                sep = Separator(model_file_dir=str(cache_dir / "sep_models"),
                                output_dir=str(work), output_format="WAV")
                sep.load_model(model_filename=MODEL)
            outs = [Path(o) if Path(o).is_absolute() else work / o for o in sep.separate(str(src))]
            n = audio.shape[0]
            parts = {}
            for o in outs:
                y, ysr = sf.read(str(o), dtype="float32", always_2d=True)
                if ysr != sr:
                    raise RuntimeError(f"{an.title}: separator wrote {ysr} Hz, track is {sr}")
                parts["vocals" if "(vocals)" in o.name.lower() else "inst"] = \
                    np.pad(y, ((0, max(0, n - len(y))), (0, 0)))[:n]
                o.unlink()
            src.unlink()
            # The separator peak-normalises what it writes; its two outputs sum
            # to the mix, so the scale that rebuilds the original undoes it.
            tot = (parts["inst"] + parts["vocals"]).ravel().astype(np.float64)
            scale = float(audio.ravel() @ tot / (tot @ tot)) if tot.any() else 1.0
            inst = parts["inst"] * np.float32(scale)
            peak = float(np.max(np.abs(inst))) if inst.size else 0.0
            gain = 1.0 / peak if peak > 1.0 else 1.0
            subtype = "PCM_24" if gain < stems.DEEP_HEADROOM_GAIN else manifest.get("subtype", "PCM_16")
            path = folder / stems.INSTRUMENTAL_FILE
            sf.write(str(path), inst * np.float32(gain), sr, subtype=subtype)
            manifest["stems"]["instrumental"] = {
                "source_model": MODEL.removesuffix(".ckpt"),
                "gain": round(gain, 6),
                "peak": round(peak, 4),
                "rms": round(float(np.sqrt(np.mean(np.square(inst, dtype=np.float64)))), 6),
                "bytes": path.stat().st_size,
            }
            stems.manifest_path(an.track_id, cache_dir).write_text(
                json.dumps(manifest, indent=1), encoding="utf-8")
            print(f"{an.title}: level scale {scale:.3f}, peak {peak:.3f}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    separate_all([a for a in args if a != "--force"], Path("cache"), force="--force" in args)
