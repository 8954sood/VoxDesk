"""Local voice profiles. No networking or automatic enrollment."""
from __future__ import annotations

import json
import math
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from .settings import ID, json_write

RATE = 16_000
MIN_SECONDS = 3
TARGET_SECONDS = 8
MAX_SECONDS = 60
MAX_TAKES = 8


@dataclass(frozen=True)
class Take:
    key: str
    label: str
    seconds: float
    voiced_fraction: float
    clip_fraction: float
    score: float


@dataclass(frozen=True)
class Profile:
    key: str
    name: str
    takes: tuple[Take, ...] = ()
    selected: str = ""


def clean_name(text: str) -> str:
    return (" ".join(str(text).split()).strip())[:80]


def mono16(data: np.ndarray, rate: float) -> np.ndarray:
    """Downmix and repack to finite little-endian-compatible float32 mono."""
    x = np.asarray(data, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1, dtype=np.float32)
    if x.ndim != 1 or not x.size or np.any(~np.isfinite(x)) or not math.isfinite(rate) or not 1_000 <= rate <= 384_000:
        raise ValueError("유효하지 않은 오디오입니다.")
    if rate != RATE:
        x = soxr.resample(x, rate, RATE, quality="HQ")
    return np.ascontiguousarray(x, dtype=np.float32)


def load_audio(path: Path, *, max_seconds: int = MAX_SECONDS) -> np.ndarray:
    with sf.SoundFile(path) as f:
        if not 8000 <= f.samplerate <= 192000 or not 1 <= f.channels <= 16:
            raise ValueError("지원하지 않는 채널 수 또는 샘플레이트입니다.")
        if len(f) > f.samplerate * max_seconds:
            raise ValueError(f"최대 {max_seconds}초까지 불러올 수 있어요.")
        return mono16(f.read(f.samplerate * max_seconds, dtype="float32", always_2d=True), f.samplerate)


def assess(x: np.ndarray) -> tuple[float, float, float]:
    y = np.asarray(x, np.float32).reshape(-1)
    if len(y) < RATE * MIN_SECONDS:
        raise ValueError("음성 샘플이 너무 짧아요. 최소 3초가 필요해요.")
    n = (len(y) // 320) * 320
    rms = np.sqrt(np.mean(y[:n].reshape(-1, 320) ** 2, axis=1))
    q_peak = np.percentile(rms, 85)
    active = np.mean(rms > max(float(q_peak) * 0.14, 0.003))
    clip = float(np.mean(np.abs(y) >= 0.98))
    if q_peak < 0.004 or active < 0.15:
        raise ValueError("목소리가 너무 작거나 무음이 길어요. 혼자 말한 새 녹음을 사용하세요.")
    score = float(np.clip(q_peak / 0.05, 0, 1.0) + min(float(active), 0.82) * 1.8 - min(10.0, clip * 40))
    return float(active), clip, score


def write_wav(path: Path, raw: np.ndarray, rate: int = RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.stem, suffix=".wav", dir=path.parent)
    os.close(fd)
    try:
        sf.write(tmp, np.clip(raw, -1, 1), rate, subtype="PCM_16", format="WAV")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class ProfileStore:
    def __init__(self, root: Path):
        self.root = root
        self.index = root / "profiles.json"
        self.items: list[Profile] = []
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.index.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, list):
            return
        seen: set[str] = set()
        for record in raw:
            try:
                key = record["key"]
                if not isinstance(key, str) or not ID.fullmatch(key) or key in seen:
                    continue
                name = clean_name(record["name"])
                if not name:
                    continue
                takes: list[Take] = []
                for row in record.get("takes", [])[:MAX_TAKES]:
                    try:
                        take = Take(**row)
                        if (isinstance(take.key, str) and ID.fullmatch(take.key) and
                                self.path(key, take.key).is_file() and all(math.isfinite(v) for v in (
                                take.seconds, take.voiced_fraction, take.clip_fraction, take.score))):
                            takes.append(take)
                    except (ValueError, TypeError):
                        continue
                sel = record.get("selected", "")
                self.items.append(Profile(key, name, tuple(takes),
                                          sel if sel in {t.key for t in takes} else ""))
                seen.add(key)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue

    def _save(self, items: list[Profile]) -> None:
        from dataclasses import asdict
        json_write(self.index, [asdict(p) for p in items])
        self.items = items

    def path(self, profile: str, take: str) -> Path:
        if not ID.fullmatch(profile) or not ID.fullmatch(take):
            raise ValueError("잘못된 프로필 또는 샘플입니다.")
        return self.root / profile / (take + ".wav")

    def get(self, key: str | None) -> Profile | None:
        return next((p for p in self.items if p.key == key), None)

    def _need(self, key: str) -> Profile:
        item = self.get(key)
        if item is None:
            raise ValueError("프로필을 먼저 선택하세요.")
        return item

    def _replace(self, item: Profile) -> None:
        self._save([item if p.key == item.key else p for p in self.items])

    def create(self, name: str) -> str:
        name = clean_name(name)
        if not name:
            raise ValueError("프로필 이름을 입력하세요.")
        item = Profile(uuid.uuid4().hex, name)
        self._save([*self.items, item])
        return item.key

    def rename(self, key: str, name: str) -> None:
        p = self._need(key)
        name = clean_name(name)
        if not name:
            raise ValueError("프로필 이름을 입력하세요.")
        self._replace(Profile(key, name, p.takes, p.selected))

    def remove(self, key: str) -> None:
        p = self._need(key)
        self._save([i for i in self.items if i.key != key])
        for t in p.takes:
            self.path(key, t.key).unlink(missing_ok=True)
        try:
            (self.root / key).rmdir()
        except OSError:
            pass

    def add(self, key: str, label: str, x: np.ndarray) -> Take:
        p = self._need(key)
        if len(p.takes) >= MAX_TAKES:
            raise ValueError(f"프로필마다 최대 {MAX_TAKES}개까지 등록할 수 있어요.")
        x = np.asarray(x, np.float32)
        if x.ndim != 1 or np.any(~np.isfinite(x)) or len(x) > MAX_SECONDS * RATE:
            raise ValueError(f"유효하지 않은 샘플이거나 {MAX_SECONDS}초를 초과했어요.")
        active, clip, score = assess(x)
        take = Take(uuid.uuid4().hex, clean_name(label) or "녹음", len(x) / RATE, active, clip, score)
        target = self.path(key, take.key)
        write_wav(target, x)
        try:
            self._replace(Profile(key, p.name, (*p.takes, take), p.selected))
        except Exception:
            target.unlink(missing_ok=True)
            raise
        return take

    def select(self, key: str, take_key: str = "") -> None:
        p = self._need(key)
        if take_key and not any(t.key == take_key for t in p.takes):
            raise ValueError("등록되지 않은 샘플입니다.")
        self._replace(Profile(key, p.name, p.takes, take_key))

    def remove_take(self, key: str, take_key: str) -> None:
        p = self._need(key)
        path = self.path(key, take_key)
        self._replace(Profile(key, p.name, tuple(t for t in p.takes if t.key != take_key),
                              "" if p.selected == take_key else p.selected))
        path.unlink(missing_ok=True)

    def audio(self, key: str, take_key: str) -> np.ndarray:
        p = self._need(key)
        if not any(t.key == take_key for t in p.takes):
            raise ValueError("등록되지 않은 샘플입니다.")
        return load_audio(self.path(key, take_key))

    def selected_take(self, key: str) -> Take:
        p = self._need(key)
        if not p.takes:
            raise ValueError("먼저 혼자 말한 음성 샘플을 등록하세요.")
        if p.selected:
            t = next((t for t in p.takes if t.key == p.selected), None)
            if t:
                return t
        return max(p.takes, key=lambda t: (t.score, -abs(t.seconds - TARGET_SECONDS)))

    def reference(self, key: str) -> np.ndarray:
        return self.audio(key, self.selected_take(key).key)
