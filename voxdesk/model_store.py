"""Pinned, pull-only VoxLock assets. Never accesses profiles or audio."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

REPO = "arbazsiddiqui/voxlock"
REVISION = "2413b292bc2c337bfc19a9802aaf3e011e68e9c4"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/onnx/v2/"
PRECISIONS = {
    "int8": ("enroll", "chunk_int8"),
    "int8-full": ("enroll", "chunk_int8_full"),
    "fp16": ("enroll_fp16", "chunk_fp16"),
    "fp32": ("enroll", "chunk"),
}
ASSETS = {
    "enroll.onnx": (21023799, "81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29"),
    "chunk_int8.onnx": (56560589, "c50ffdc8d723fd4f91cb08889f3d0143491f95967b705f35c444a0b4afe88172"),
    "chunk_int8_full.onnx": (53918181, "74370a17831ef80bb834d9824f6ba36b3168ebbf472d47c3b23432049c577ad4"),
    "chunk.onnx": (77788950, "11093eda6001794ffa03cd018dc343b12848fc739a2f151e26530e0a66f9659a"),
    "enroll_fp16.onnx": (10893975, "96515a725cf0466450a41c565887a07e8c0fb0c89f6bbfbc01214433029a2f6c"),
    "chunk_fp16.onnx": (38947947, "c4850d3bff7cacfed360ef4708a448ced1b6bf0eb43aff06e764099c9db02e3b"),
}
BLOCK = 256 * 1024


class Cancelled(Exception):
    pass


def _check_cancel(cancel):
    if cancel():
        raise Cancelled()


def _url_allowed(url):
    p = urlsplit(url)
    h = p.hostname or ""
    return (p.scheme == "https" and p.username is None and p.password is None
            and p.port in (None, 443)
            and (h == "huggingface.co" or h.endswith(".cdn.hf.co")
                 or h in {"cdn-lfs.huggingface.co", "cdn-lfs.hf.co",
                          "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co", "cas-bridge.xethub.hf.co"}))


class _Redirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _url_allowed(newurl):
            raise RuntimeError("허용되지 않은 모델 다운로드 주소로 연결이 변경됐어요.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch(url):
    # No tokens, cookies, telemetry or recording data. Keep standard TLS verification.
    return build_opener(_Redirects()).open(
        Request(url, headers={"User-Agent": "VoxDesk-model-download/1", "Accept-Encoding": "identity"}),
        timeout=12)


class ModelStore:
    @property
    def assets(self):
        return ASSETS

    def url(self, name):
        return BASE + name + "?download=true"

    def __init__(self, data_dir, legacy=None, *, fetch=None):
        self.root = Path(data_dir) / "models" / REVISION
        self.legacy = Path(legacy) if legacy else None
        self._verified = {}
        self._lock = threading.Lock()
        self._fetch = fetch or _fetch

    @staticmethod
    def names(precision):
        return tuple(name + ".onnx" for name in PRECISIONS[precision])

    @staticmethod
    def _stamp(path):
        try:
            s = path.stat()
            return (s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino, s.st_dev) if path.is_file() else None
        except OSError:
            return None

    @staticmethod
    def _cacheable(stamp):
        # A Windows filesystem can give two same-size writes the same mtime.
        # Only reuse a digest checked after the modification tick has elapsed.
        return os.name != "nt" or time.time_ns() - stamp[1] > 2_000_000_000

    def _trusted(self, name):
        return self._valid_cache(name, lambda: False, previously_verified=True)

    def ready(self, precision):
        return all(self._trusted(name) for name in self.names(precision))

    def bytes_needed(self, precision):
        return sum(self.assets[name][0] for name in self.names(precision) if not self._trusted(name))

    def _valid_cache(self, name, cancel, *, previously_verified=False):
        path = self.root / name
        stamp = self._stamp(path)
        size, expected = self.assets[name]
        if not stamp or stamp[0] != size:
            return False
        last_stamp, valid, reusable = self._verified.get(name, (None, False, False))
        if last_stamp == stamp and reusable:
            return valid
        if previously_verified and (last_stamp != stamp or not valid):
            return False
        cacheable = self._cacheable(stamp)
        sha = hashlib.sha256()
        try:
            with path.open("rb") as fin:
                while chunk := fin.read(BLOCK):
                    _check_cancel(cancel)
                    sha.update(chunk)
        except OSError:
            return False
        if self._stamp(path) != stamp:
            return False
        valid = sha.hexdigest() == expected
        self._verified[name] = (stamp, valid, cacheable)
        return valid

    def _install(self, name, src, cancel, update):
        size, expected = self.assets[name]
        self.root.mkdir(parents=True, exist_ok=True)
        final = self.root / name
        fd, temp = tempfile.mkstemp(prefix=f".{name}.", suffix=".part", dir=self.root)
        sha, count = hashlib.sha256(), 0
        try:
            with os.fdopen(fd, "wb") as out:
                while True:
                    _check_cancel(cancel)
                    chunk = src.read(BLOCK)
                    if not chunk:
                        break
                    count += len(chunk)
                    if count > size:
                        raise ValueError("다운로드 파일 크기가 예상과 달라요.")
                    sha.update(chunk)
                    out.write(chunk)
                    update(count)
                if count != size or sha.hexdigest() != expected:
                    raise ValueError("모델 무결성 검사에 실패했어요. 다시 시도해 주세요.")
                out.flush()
                os.fsync(out.fileno())
            _check_cancel(cancel)
            os.replace(temp, final)
            stamp = self._stamp(final)
            if stamp:
                self._verified[name] = (stamp, True, self._cacheable(stamp))
        finally:
            Path(temp).unlink(missing_ok=True)

    def prepare(self, precision, *, online=False, cancel=lambda: False,
                progress=lambda done, total: None):
        """Verify cache and import legacy files; only online=True can issue GETs."""
        names = self.names(precision)
        with self._lock:
            missing = []
            for name in names:
                _check_cancel(cancel)
                if self._valid_cache(name, cancel):
                    continue
                old = self.legacy / name if self.legacy else None
                stamp = self._stamp(old) if old else None
                if stamp and stamp[0] == self.assets[name][0]:
                    try:
                        with old.open("rb") as src:
                            self._install(name, src, cancel, lambda _: None)
                        continue
                    except (OSError, ValueError):
                        pass
                missing.append(name)
            if not online or not missing:
                return not missing
            total = sum(self.assets[name][0] for name in missing)
            done = 0
            progress(done, total)
            for name in missing:
                _check_cancel(cancel)
                last = -1
                def update(count):
                    nonlocal last
                    pct = min(99, (done + count) * 100 // total)
                    if pct != last:
                        progress(min(done + count, total - 1), total)
                        last = pct
                try:
                    with self._fetch(self.url(name)) as src:
                        self._install(name, src, cancel, update)
                except HTTPError as exc:
                    code = exc.code
                    exc.close()
                    raise RuntimeError(f"모델 서버에서 오류가 발생했어요 (HTTP {code}). 다시 시도해 주세요.") from None
                except (URLError, TimeoutError, ConnectionError):
                    raise RuntimeError("모델 서버에 연결할 수 없어요. 인터넷 연결을 확인한 뒤 다시 시도해 주세요.") from None
                done += self.assets[name][0]
                progress(done, total)
            return True


DF_REV = "978576aa8400552a4ce9730838c635aa30db5e61"
DF_BASE = f"https://raw.githubusercontent.com/Rikorose/DeepFilterNet/{DF_REV}/models/"
DF_FILES = {"standard": "DeepFilterNet3_onnx.tar.gz", "low_latency": "DeepFilterNet3_ll_onnx.tar.gz"}


class DeepFilterStore(ModelStore):
    assets = {
        DF_FILES["standard"]: (7983136, "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"),
        DF_FILES["low_latency"]: (36359660, "5998e58e8ba0e09bb76986ef97b84afa065a571ef282d4a1222f341e3251cf3a"),
    }

    def __init__(self, data_dir, *, fetch=None):
        super().__init__(data_dir, fetch=fetch)
        self.root = Path(data_dir) / "models" / "deepfilternet3" / DF_REV

    @staticmethod
    def names(variant):
        return (DF_FILES[variant],)

    def url(self, name):
        return DF_BASE + name

    def installed(self, variant):
        return self._valid_cache(DF_FILES[variant], lambda: False)

    def weights(self, variant):
        name = DF_FILES[variant]
        # Validate the exact bytes passed to the decoder, also for non-UI callers.
        try:
            with (self.root / name).open("rb") as src:
                size, expected = self.assets[name]
                blob = src.read(size + 1)
                if len(blob) == size and hashlib.sha256(blob).hexdigest() == expected:
                    return blob
        except FileNotFoundError:
            pass
        raise RuntimeError("설정 → 음성 처리에서 선택한 DeepFilterNet3 모델을 설치하세요.")
