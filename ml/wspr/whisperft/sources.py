"""Public whispered-speech sources, pinned, written into a common manifest.

Every source ends up as 16 kHz mono 16-bit WAVs under <root>/<source>/ plus rows in
<root>/manifest.jsonl:  {"id", "path", "text", "source", "speaker", "split"}.

Splits never share a text between train and test where the source allows it:
  ears     train p001-p099, val p100-p101, test p102-p107 (by speaker; NOTE every EARS
           speaker reads the same 12 whispered passages, so EARS test measures new voices
           on seen texts, never new texts)
  hebrish  one speaker; split by sentence_id hash (15% test)
  tts      macOS "Whisper" voice; Harvard parts 1-5 train, part 6 test; the 50 app
           dictation sentences test only

Licenses: EARS CC BY-NC 4.0 (Meta), Hebrish/Whispered-Sentences CC BY 4.0 (Daniel
Rosehill). Nothing here is redistributed by this repo; data stays under data/.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import tempfile
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

RATE = 16000

EARS_COMMIT = "613935413a2eac115d191fffc5c74b34ca7cc884"
EARS_ZIP = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset/p{:03d}.zip"
EARS_TRANSCRIPTS = f"https://raw.githubusercontent.com/facebookresearch/ears_dataset/{EARS_COMMIT}/transcripts.json"

HEBRISH_REPO = "Hebrish/Whispered-Sentences"
HEBRISH_REVISION = "05195d684709620db226906327f8c1a456c716b9"

SWIFT_ROOT = Path(__file__).resolve().parents[3] / "mac/WsprCore/Sources/WsprCore"


@dataclass
class Row:
    id: str
    path: str
    text: str
    source: str
    speaker: str
    split: str


# ------------------------------------------------------------------ audio helpers

def to_mono16k(x: np.ndarray, rate: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if rate != RATE:
        g = np.gcd(int(rate), RATE)
        x = resample_poly(x, RATE // g, int(rate) // g)
    return x.astype(np.float32)


def write_wav16(path: Path, x: np.ndarray, rate: int = RATE) -> None:
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(x, -1, 1), rate, subtype="PCM_16")


def read_audio(path_or_bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    x, r = sf.read(src, dtype="float32", always_2d=False)
    return x, int(r)


def hash_split(key: str, test_frac: float = 0.15) -> str:
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_frac else "train"


# ------------------------------------------------------------------ remote zip

class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, so zipfile can pull single
    members out of a large remote archive without downloading the rest."""

    def __init__(self, url: str, timeout: float = 120):
        self.timeout = timeout
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout) as r:
            self.url = r.geturl()
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 3:
                    raise
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


# ------------------------------------------------------------------ EARS

def ears_split(speaker: int) -> str:
    return "train" if speaker <= 99 else ("val" if speaker <= 101 else "test")


def fetch_ears(root: Path, speakers=range(1, 108), log=print) -> list[Row]:
    out = root / "ears"
    out.mkdir(parents=True, exist_ok=True)
    tpath = out / "transcripts.json"
    if not tpath.exists():
        urllib.request.urlretrieve(EARS_TRANSCRIPTS, tpath)
    transcripts = json.loads(tpath.read_text())
    rows = []
    for sp in speakers:
        spk = f"p{sp:03d}"
        done = out / spk / ".done"
        if not done.exists():
            z = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(EARS_ZIP.format(sp)), buffer_size=1 << 20))
            members = [i for i in z.infolist() if i.filename.endswith("_whisper.wav")]
            for i in members:
                x, r = read_audio(z.read(i))
                write_wav16(out / spk / Path(i.filename).name, to_mono16k(x, r))
            done.write_text(str(len(members)))
            log(f"ears {spk}: {len(members)} whispered files")
        for wav in sorted((out / spk).glob("*_whisper.wav")):
            key = wav.stem
            rows.append(Row(id=f"ears-{spk}-{key}", path=str(wav), text=transcripts[key], source="ears",
                            speaker=spk, split=ears_split(sp)))
    return rows


# ------------------------------------------------------------------ Hebrish

def fetch_hebrish(root: Path, log=print) -> list[Row]:
    import pyarrow.parquet as pq
    out = root / "hebrish"
    out.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/datasets/{HEBRISH_REPO}/tree/{HEBRISH_REVISION}/data"
    files = [f["path"] for f in json.loads(urllib.request.urlopen(api, timeout=60).read())]
    rows = []
    for f in files:
        local = out / "parquet" / Path(f).name
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(
                f"https://huggingface.co/datasets/{HEBRISH_REPO}/resolve/{HEBRISH_REVISION}/{f}", local)
        # Only audio + transcript columns are read; the source has other metadata we ignore.
        t = pq.read_table(local, columns=["audio", "id", "text", "task", "sentence_id"])
        for r in t.to_pylist():
            if r["task"] != "whispered" or not r["text"] or not r["audio"] or not r["audio"].get("bytes"):
                continue
            wav = out / "wav" / f"{r['id']}.wav"
            if not wav.exists():
                x, sr = read_audio(r["audio"]["bytes"])
                write_wav16(wav, to_mono16k(x, sr))
            rows.append(Row(id=f"hebrish-{r['id']}", path=str(wav), text=r["text"].strip(), source="hebrish",
                            speaker="hebrish", split=hash_split(r["sentence_id"] or r["text"])))
    log(f"hebrish: {len(rows)} whispered takes")
    return rows


# ------------------------------------------------------------------ macOS TTS

def swift_string_list(path: Path, start_marker: str, end_marker: str) -> list[str]:
    src = path.read_text()
    block = src[src.index(start_marker):]
    block = block[: block.index(end_marker)]
    return [json.loads(m) for m in re.findall(r'^\s*("(?:[^"\\]|\\.)*"),\s*$', block, re.M)]


def harvard_sentences() -> list[str]:
    return swift_string_list(SWIFT_ROOT / "HarvardSentences.swift", "static let all", "    ]")


def app_sentences() -> list[str]:
    return swift_string_list(SWIFT_ROOT / "PromptSets.swift", "static let sentences", "responseWindow:")


def fetch_tts(root: Path, voice: str = "Whisper", log=print) -> list[Row]:
    out = root / "tts"
    harvard, app = harvard_sentences(), app_sentences()
    assert len(harvard) == 720 and len(app) == 50, (len(harvard), len(app))
    items = [(f"harvard{i:03d}", s, "train" if i < 600 else "test") for i, s in enumerate(harvard)]
    items += [(f"app{i:02d}", s, "test") for i, s in enumerate(app)]
    rows = []
    rates = [160, 180, 200]  # words per minute, for a little prosodic variety
    with tempfile.TemporaryDirectory() as td:
        for k, (key, text, split) in enumerate(items):
            wav = out / f"{key}.wav"
            if not wav.exists():
                tmp = Path(td) / "u.wav"
                subprocess.run(["say", "-v", voice, "-r", str(rates[k % 3]), "-o", str(tmp),
                                "--data-format=LEI16@22050", text], check=True)
                x, r = read_audio(str(tmp))
                write_wav16(wav, to_mono16k(x, r))
            rows.append(Row(id=f"tts-{key}", path=str(wav), text=text, source="tts", speaker=f"say-{voice}",
                            split=split))
    log(f"tts: {len(rows)} utterances")
    return rows


# ------------------------------------------------------------------ manifest

def write_manifest(root: Path, rows: list[Row]) -> Path:
    p = root / "manifest.jsonl"
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(asdict(r)) + "\n")
    return p


def read_manifest(root: Path) -> list[Row]:
    return [Row(**json.loads(l)) for l in (root / "manifest.jsonl").read_text().splitlines() if l.strip()]
