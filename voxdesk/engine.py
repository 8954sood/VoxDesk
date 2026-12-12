"""Windows device discovery, reference preparation and Rust engine control."""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
import math
import re
import stat
import sys
import threading
import time
import numpy as np
import subprocess
import tempfile
import json

from .dsp import RATE, MODEL_RATE
from .model_store import PRECISIONS
from . import native_vac, watchdog

DELAYS = {"standard": 1440, "low_latency": 480}
LOW_LATENCY_SYNTHESIS_ADVANCE = 312
FAST_SYNTHESIS_ADVANCE = 288

VIRTUAL_DEVICE = re.compile(r"cable|vb.audio|voicemeeter|virtual|loopback|blackhole|vac\b|"
                     r"stereo mix|monitor of|소나.*가상|가상|스테레오 믹스", re.I)

@dataclass(frozen=True)
class Device:
    index: int
    name: str
    inputs: int
    outputs: int
    api: str
    rate: float
    endpoint_id: str = ""


@dataclass(frozen=True)
class EngineConfig:
    precision: str = "int8"
    device: str = "auto"
    threads: int = 2
    chunk_ms: int = 16
    buffer_ms: int = 8
    input_gain_db: float = 0.0
    output_gain_db: float = 0.0
    denoise: bool = False
    prewarm: bool = False
    clarity: bool = True
    short_output_period: bool = False
    low_latency_denoise: bool = False
    noise_model: str = "standard"
    native48: bool = False

    @property
    def use_low_latency_denoise(self):
        return self.low_latency_denoise and self.denoise and self.chunk_ms == 8

    @property
    def synthesis_advance(self):
        if not self.use_low_latency_denoise:
            return 0
        return LOW_LATENCY_SYNTHESIS_ADVANCE if self.noise_model == "low_latency" else FAST_SYNTHESIS_ADVANCE

    def checked(self):
        if self.native48 and self.device == "gpu":
            raise ValueError("48 kHz 모델은 Auto 또는 CPU를 선택하세요.")
        if type(self.native48) is not bool:
            raise ValueError("Invalid model family")
        if self.noise_model not in DELAYS:
            raise ValueError("지원하지 않는 DeepFilterNet3 모델입니다.")
        if type(self.short_output_period) is not bool or type(self.low_latency_denoise) is not bool:
            raise ValueError("출력 주기 설정이 올바르지 않습니다.")
        if self.precision not in PRECISIONS or self.device not in ("auto", "cpu", "gpu"):
            raise ValueError("유효한 모델과 추론 장치를 선택해 주세요.")
        if (self.threads not in range(1, 9) or self.chunk_ms not in (8,16,24,32,40,48)
                or not 0 <= self.buffer_ms <= 60):
            raise ValueError("스레드, 청크 또는 버퍼 설정이 범위를 벗어났습니다.")
        if not all(math.isfinite(g) and -24 <= g <= 18
                   for g in (self.input_gain_db, self.output_gain_db)):
            raise ValueError("게인은 -24~+18 dB 범위로 지정해 주세요.")
        return self


PRESETS = {
    "low": EngineConfig(threads=1, chunk_ms=16, buffer_ms=0),
    "balanced": EngineConfig(chunk_ms=32, buffer_ms=12),
    "strong": EngineConfig(chunk_ms=32, buffer_ms=12, prewarm=True),
}


NATIVE_PRESETS = {
    "low": EngineConfig(native48=True, device="cpu", threads=1, chunk_ms=8, buffer_ms=5,
                        clarity=False, short_output_period=True),
    "balanced": EngineConfig(native48=True, device="cpu", threads=1, chunk_ms=8, buffer_ms=15,
                             clarity=False, short_output_period=True),
    "strong": EngineConfig(native48=True, device="cpu", threads=1, chunk_ms=8, buffer_ms=20,
                           clarity=False, prewarm=True, short_output_period=True, denoise=True),
}


def _sd():
    import sounddevice
    return sounddevice


_device_lock = threading.RLock()


def devices(refresh=False, *, reopen=False):
    sd = _sd()
    with _device_lock:
        if reopen and sys.platform == "win32":
            if sd._initialized:
                sd._terminate()
            sd._initialize()
        elif refresh and sys.platform == "win32":
            # Sounddevice's bundled Windows DLL exports the host API extension.
            # Only request this when the app has closed its live streams.
            try:
                import ctypes
                lib = ctypes.CDLL(sd._libname)
                update = lib.PaWasapi_UpdateDeviceList
                update.restype = ctypes.c_int
                update()
            except (AttributeError, OSError):
                pass
        return _device_rows(sd)


def _ks_render_period(name):
    if re.search(r"\(virtual cable 1\)$", name, re.I):
        return 240
    return None


def _wasapi_endpoint_id(library, index):
    import ctypes as ct
    pointer = ct.c_void_p
    device = pointer()
    # PortAudio owns this IMMDevice until its device list is refreshed.
    if library.PaWasapi_GetIMMDevice(index, ct.byref(device)) or not device:
        return ""
    methods = ct.cast(device, ct.POINTER(ct.POINTER(pointer))).contents
    get_id = ct.WINFUNCTYPE(ct.c_long, pointer, ct.POINTER(pointer))(methods[5])
    result = pointer()
    if get_id(device, ct.byref(result)) < 0:
        return ""
    try:
        return ct.wstring_at(result)
    finally:
        ct.windll.ole32.CoTaskMemFree(result)


def _device_rows(sd):
    hosts = sd.query_hostapis()
    library = None
    if sys.platform == "win32":
        import ctypes
        try:
            dll = ctypes.CDLL(sd._libname)
            if hasattr(dll, "PaWasapi_GetIMMDevice"):
                library = dll
        except (OSError, AttributeError):
            pass
    out = []
    for index, d in enumerate(sd.query_devices()):
        api = hosts[d["hostapi"]]["name"]
        if sys.platform == "win32" and "WASAPI" not in api.upper():
            if not ("WDM-KS" in api.upper() and d["max_output_channels"] >= 2
                    and _ks_render_period(d["name"])):
                continue
        if d["max_input_channels"] or d["max_output_channels"]:
            out.append(Device(index, d["name"], d["max_input_channels"],
                              d["max_output_channels"], api, d["default_samplerate"],
                              _wasapi_endpoint_id(library, index) if library and
                              "WASAPI" in api.upper() and d["max_input_channels"] else ""))
    return out


def gpu_available():
    return (native_vac.runtime_dir() / "DirectML.dll").is_file()


def read_audio(path, rate=MODEL_RATE):
    import soundfile as sf
    import soxr
    # Read only the first five minutes, bounded even with an untrusted duration header.
    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        if not 8000 <= sr <= 192000 or f.channels > 16:
            raise ValueError("지원하지 않는 채널 수 또는 샘플레이트입니다.")
        if f.frames > sr * 300:
            raise ValueError("입력 파일은 5분 이하로 잘라 주세요.")
        x = f.read(sr * 300 + 1, dtype="float32", always_2d=True).mean(axis=1)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("오디오가 비어 있거나 손상됐습니다.")
    return (soxr.resample(x, sr, rate) if sr != rate else x).astype(np.float32)


def score_reference(audio, rate=MODEL_RATE):
    """Choose a clean 3 s sample; don't concatenate discontinuous takes."""
    samples = rate * 3
    x = np.asarray(audio, dtype=np.float32)[:rate * 40]
    if len(x) < samples:
        raise ValueError("레퍼런스는 실제로 말한 음성이 담긴 3초 이상이어야 합니다.")
    best = None
    stride = rate // 4
    starts = list(range(0, len(x) - samples + 1, stride))
    if starts[-1] != len(x) - samples:
        starts.append(len(x) - samples)
    for i in starts:
        y = x[i:i + samples]
        rms = np.sqrt(np.mean(y.reshape(-1, rate // 50) ** 2, axis=1) + 1e-12)
        hot = float(np.percentile(rms, 80))
        clip = float(np.mean(np.abs(y) >= .98))
        if hot < .004 or clip > .015:
            continue
        voiced = float(np.mean(rms > max(.003, hot * .20)))
        if voiced < .24:
            continue
        floor = float(np.percentile(rms, 12))
        score = (2 * min(voiced, .8) + .075 * np.clip(20 * np.log10(hot / (floor + .0004)), 0, 26)
                 - 60 * clip - .10 * abs(20 * np.log10(hot) + 23))
        if best is None or score > best[0]:
            best = (float(score), y.copy())
    if best is None:
        raise ValueError("음성이 너무 작거나, 무음이 많거나, 입력이 클리핑됐습니다.")
    return best


def prepare_reference(paths, native48=False):
    ranked, errors = [], []
    for path in list(paths)[:8]:
        try:
            if native48:
                import soundfile as sf
                if sf.info(path).samplerate < RATE:
                    raise ValueError("48 kHz 모드에서 새 음성 프로필을 등록해 주세요.")
                ranked.append(score_reference(read_audio(path, RATE), RATE))
            else:
                ranked.append(score_reference(read_audio(path)))
        except Exception as e:
            errors.append(str(e))
    if not ranked:
        raise ValueError(errors[0] if errors else "목소리 프로필을 먼저 등록해 주세요.")
    return max(ranked, key=lambda row: row[0])[1]



def _model_reference(paths, config):
    if config.native48:
        return prepare_reference(paths, native48=True)
    return prepare_reference(paths)


def file_separate(input_path, reference_paths, model_dir, config, *, cancel=None, output_rate=None):
    if output_rate is None:
        output_rate = RATE if config.native48 else MODEL_RATE
    return _separate_samples(read_audio(input_path, RATE), _model_reference(reference_paths, config),
                             model_dir, config, output_rate=output_rate, cancel=cancel)


def _separate_samples(raw, ref, model_dir, config, *, output_rate, cancel=None):
    import soxr
    if output_rate not in (RATE, MODEL_RATE):
        raise ValueError("지원하지 않는 테스트 출력 샘플레이트입니다.")
    with tempfile.TemporaryDirectory(prefix="VoxDesk-file-") as tmp:
        directory = Path(tmp)
        cfg = native_vac.model_config(directory, model_dir, ref, config)
        cfg["stimulus"] = str(directory / "source.f32")
        np.asarray(raw, dtype="<f4").tofile(cfg["stimulus"])
        with native_vac.spawn(directory, cfg, stderr=subprocess.PIPE) as proc:
            try:
                while True:
                    if cancel and cancel():
                        raise InterruptedError("파일 테스트를 취소했습니다.")
                    try:
                        _, error = proc.communicate(timeout=.1)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if proc.returncode:
                raise RuntimeError(error.strip() or "Rust 파일 분리 실패")
        voice = np.fromfile(cfg["result"], dtype="<f4")
    if len(voice) != len(raw) or not np.isfinite(voice).all():
        raise RuntimeError("Rust 모델 출력 길이 또는 값이 올바르지 않습니다.")
    if output_rate != RATE:
        return tuple(soxr.resample(x, RATE, output_rate) for x in (raw, voice))
    return raw, voice


def clean_abandoned_sessions(root: Path):
    """Called by the GUI launcher while it holds the data directory's instance lock."""
    def ordinary_directory(path):
        try:
            info = path.lstat()
        except OSError:
            return False
        linked = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        return stat.S_ISDIR(info.st_mode) and not linked

    if not ordinary_directory(root):
        return
    for directory in root.glob("VoxDesk-live-*"):
        if not ordinary_directory(directory):
            continue
        try:
            marker = directory / ".voxdesk-session"
            if not stat.S_ISREG(marker.lstat().st_mode) or marker.stat().st_size:
                continue
            for item in directory.iterdir():
                if (item.name in {"enrollment.f32", "error.log", "stream.json"}
                        or re.fullmatch(r"(mic|voice)-[0-9]+\.f32", item.name)):
                    item.unlink(missing_ok=True)
            marker.unlink()
            directory.rmdir()
        except OSError:
            # A dying child may still have stderr open. Retry on the next launch.
            continue


class LiveEngine:
    """Own one Rust worker. The GUI only exchanges control messages and meters."""
    def __init__(self, model_dir, *, session_root=None):
        self.models = model_dir
        self.session_root = session_root
        self.lock = threading.RLock()
        self.session = None
        self.state = {"state": "stopped"}
        self.serial = 0
        self.debug_enabled = False
        self.test_id = 0

    def start(self, input_index, output_index, reference_paths, config, *, expected=None):
        serial = self._retire()
        with self.lock:
            if serial != self.serial:
                return
            self.state = {"state": "starting"}
        tmp = None
        session = None
        try:
            if self.session_root is not None:
                self.session_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            tmp = tempfile.TemporaryDirectory(prefix="VoxDesk-live-", dir=self.session_root)
            directory = Path(tmp.name)
            if self.session_root is not None:
                (directory / ".voxdesk-session").touch()
            rows = {d.index: d for d in devices()}
            mic, out = rows[input_index], rows[output_index]
            if expected and tuple(expected) != (mic.endpoint_id or mic.name, mic.api, out.name, out.api):
                raise ValueError("장치가 변경됐습니다. 다시 선택해 주세요.")
            cfg = native_vac.model_config(directory, self.models, _model_reference(reference_paths, config), config)
            cfg["live"] = native_vac.live_settings(rows, mic, out, 240 if config.short_output_period else 480, 0)
            cfg["live"].update(managed=True, chunk_ms=config.chunk_ms, buffer_ms=config.buffer_ms)
            if config.native48:
                cfg["live"]["fixed_buffer"] = True
            with self.lock:
                if serial != self.serial:
                    return
                session = _Session(tmp, cfg, self.debug_enabled)
                self.session = session
                worker = threading.Thread(target=self._monitor, args=(session, serial), daemon=True)
                worker.start()
                threading.Thread(target=self._watchdog, args=(session, serial), daemon=True).start()
            if not session.ready.wait(60):
                raise RuntimeError("Rust 엔진 준비 시간 초과")
            with self.lock:
                if self.session is session and self.state["state"] == "error":
                    raise RuntimeError(self.state["error"])
        except Exception as exc:
            with self.lock:
                if serial != self.serial:
                    return
                if session:
                    session.stop()
                self.state = {"state": "error", "error": str(exc),
                              "fault_code": self.state.get("fault_code")}
            raise
        finally:
            if session is None and tmp is not None:
                tmp.cleanup()

    def _watchdog(self, session, serial):
        while not session.cancel.wait(watchdog.POLL_SECONDS):
            with self.lock:
                if serial != self.serial:
                    return
                if session.proc.poll() is not None:
                    continue
                failure = watchdog.failure(session.progress, session.running_since is not None,
                                           session.initializing, session.deadline, time.monotonic(),
                                           session.last_progress)
                if failure:
                    session.failure, session.fault = failure
                    session.proc.kill()

    def _monitor(self, session, serial):
        try:
            while True:
                proc = session.proc
                for line in proc.stdout:
                    msg = json.loads(line)
                    with self.lock:
                        if serial != self.serial: return
                        received = time.monotonic()
                        sampled = received
                        if "sampled_at" in msg:
                            sampled = watchdog.sample_time(msg, received, session.latest_samples)
                            if sampled is None:
                                continue
                        if "initializing" in msg:
                            session.initializing = msg["initializing"]
                            session.deadline = time.monotonic() + watchdog.STARTUP_TIMEOUT
                        elif "progress" in msg:
                            session.last_progress = sampled
                            watchdog.observe(session.progress, msg["progress"], session.last_progress,
                                             session.running_since is not None)
                        elif msg.get("capture_opened"):
                            session.capture = {"period_frames": msg["period_frames"]}
                        elif "recorded" in msg:
                            if msg.get("id") == session.test_id:
                                session.recorded = msg["recorded"]
                                session.test_event.set()
                        else:
                            session.initializing = None
                            if session.running_since is None:
                                session.running_since = sampled
                                session.last_progress = max(session.last_progress, session.running_since)
                            session.deadline = sampled + watchdog.STATUS_TIMEOUT
                            self.state = dict(msg, notice=session.notice, capture=session.capture,
                                              stream_id=proc.pid, heartbeat_at=sampled)
                            session.ready.set()
                proc.wait()
                with self.lock:
                    if serial != self.serial: return
                    error = session.error()
                    session.test_id = None
                    session.test_event.set()
                    if session.cancel.is_set():
                        return
                    fault = session.fault or proc.returncode
                    if session.running_since and time.monotonic() - session.running_since > 15:
                        session.retries = 0
                    if session.cfg["gpu"] and fault == 22:
                        session.cfg["gpu"] = False
                        session.notice = "DirectML → CPU 분리 · " + error[:180]
                    elif not session.ready.is_set() or (fault not in (20, 21) and session.retries >= 4):
                        self.state = {"state":"error", "error":error, "fault_code":fault}
                        return
                    delay = min(30, 2 ** min(session.retries, 5))
                    session.retries += 1
                    self.state = {"state":"recovering", "error":error, "fault_code":fault,
                                  "retry":session.retries, "retry_after_s":delay}
                if session.cancel.wait(min(1, delay)): return
                if fault in (20, 21):
                    session.device_change.wait(max(0, delay - 1))
                    session.device_change.clear()
                elif session.cancel.wait(max(0, delay - 1)):
                    return
                with self.lock:
                    if serial != self.serial or session.cancel.is_set(): return
                    session.restart()
        except Exception as exc:
            with self.lock:
                if serial == self.serial:
                    self.state = {"state":"error", "error":str(exc)}
        finally:
            session.ready.set()
            session.close()

    def stop(self):
        self._retire()

    def _retire(self):
        with self.lock:
            self.serial += 1
            serial = self.serial
            session = self.session
            self.state = {"state":"stopped"}
            if session:
                session.test_event.set()
                session.stop()
        if session and not session.closed.wait(5):
            raise RuntimeError("Rust 엔진 종료 시간 초과")
        with self.lock:
            if self.session is session:
                self.session = None
        return serial

    def devices_changed(self):
        with self.lock:
            if self.session and self.state["state"] == "recovering":
                self.session.device_change.set()

    def set_debug(self, enabled):
        with self.lock:
            self.debug_enabled = enabled
            if self.session:
                self.session.debug_enabled = enabled
                if self.session.proc.poll() is None:
                    try:
                        self.session.send("debug on" if enabled else "debug off")
                    except OSError:
                        pass  # A restarting process receives the current setting in restart().

    def status(self):
        with self.lock:
            return dict(self.state)

    def begin_test(self, seconds=10):
        if not 1 <= seconds <= 20:
            raise ValueError("마이크 테스트 길이는 1~20초입니다.")
        with self.lock:
            if not self.session or self.state["state"] != "running":
                raise RuntimeError("음성 분리를 먼저 시작하세요.")
            self.test_id += 1
            self.session.send(f"record {self.test_id} {int(seconds)}")
            self.session.test_event.set()
            self.session.test_id = self.test_id
            self.session.recorded = False
            self.session.test_event = threading.Event()
            return self.test_id

    def cancel_test(self, test_id):
        with self.lock:
            if test_id is not None and self.session and self.session.test_id == test_id:
                self.session.test_id = None
                self.session.test_event.set()
                try:
                    self.session.send(f"cancel {test_id}")
                except OSError:
                    pass  # The child may have exited before its monitor handles EOF.

    def end_test(self, test_id=None):
        with self.lock:
            session = self.session
            if session and test_id is None:
                test_id = session.test_id
            if test_id is None or not session or self.state["state"] != "running" or session.test_id != test_id:
                raise RuntimeError("마이크 테스트가 중단됐습니다.")
            if session.finishing_id == test_id:
                raise RuntimeError("마이크 테스트 종료를 기다리는 중입니다.")
            event = session.test_event
            session.send(f"finish {test_id} {time.monotonic():.9f}")
            session.finishing_id = test_id
        try:
            if not event.wait(3):
                raise RuntimeError("마이크 테스트 응답 시간 초과")
            with self.lock:
                if self.session is not session or session.test_id != test_id or not session.recorded:
                    raise RuntimeError("마이크 테스트가 중단됐습니다.")
                session.retain_files()
            try:
                result = session.read_recording(test_id)
            finally:
                session.release_files()
            with self.lock:
                if (self.session is not session or session.test_id != test_id
                        or self.state["state"] != "running"):
                    raise RuntimeError("마이크 테스트가 중단됐습니다.")
                return result
        finally:
            with self.lock:
                if session.finishing_id == test_id:
                    session.finishing_id = None
                if session.test_id == test_id:
                    session.test_id = None


class _Session:
    def __init__(self, temp, cfg, debug_enabled=False):
        self.debug_enabled = debug_enabled
        self.temp = temp
        self._file_lock = threading.Lock()
        self._file_users = 1  # Session owner plus any acknowledged result readers.
        self.finishing_id = None
        self.directory = Path(temp.name)
        self.cfg = cfg
        self.ready = threading.Event()
        self.cancel = threading.Event()
        self.closed = threading.Event()
        self.recorded = False
        self.notice = ""
        self.device_change = threading.Event()
        self.retries = 0
        self.test_event = threading.Event()
        self.proc = None
        self.restart()

    def restart(self):
        self._close_pipes()
        self.initializing = None
        self.latest_samples = {}
        self.progress = {}
        self.last_progress = 0.0
        self.running_since = None
        self.fault = None
        self.test_id = None
        self.capture = {}
        self.failure = ""
        self.deadline = time.monotonic() + watchdog.STARTUP_TIMEOUT
        try:
            log = (self.directory / "error.log").open("w", encoding="utf8")
            self.has_error_log = True
        except OSError:
            log = nullcontext(subprocess.DEVNULL)
            self.has_error_log = False
        with log as error:
            self.proc = native_vac.spawn(self.directory, self.cfg, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=error)

        if self.debug_enabled:
            try:
                self.send("debug on")
            except OSError:
                pass  # Preserve the original startup failure from stderr.

    def error(self):
        if self.failure:
            return self.failure
        if self.has_error_log:
            try:
                detail = (self.directory / "error.log").read_text(encoding="utf8", errors="replace").strip()
                if detail:
                    return detail
            except OSError:
                pass
        code = self.proc.returncode
        stage = {20: "마이크 입력", 21: "VAC 출력", 22: "VoxLock 모델", 23: "DeepFilterNet3"}.get(code)
        if stage:
            return f"{stage} 오류로 엔진이 종료됐습니다 (코드 {code})."
        return "Rust 음성 엔진이 종료됐습니다."

    def send(self, command):
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def stop(self):
        self.cancel.set()
        self.device_change.set()
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    def _close_pipes(self):
        if self.proc:
            for pipe in (self.proc.stdin, self.proc.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass  # A killed child can have unread buffered commands.

    def read_recording(self, test_id):
        paths = [self.directory / f"{name}-{test_id}.f32" for name in ("mic", "voice")]
        with ExitStack() as cleanup:
            for path in paths:
                cleanup.callback(path.unlink, missing_ok=True)
            return tuple(np.fromfile(path, dtype="<f4") for path in paths)

    def retain_files(self):
        with self._file_lock:
            if not self._file_users:
                raise RuntimeError("마이크 테스트가 중단됐습니다.")
            self._file_users += 1

    def release_files(self):
        with self._file_lock:
            self._file_users -= 1
            last = self._file_users == 0
        if last:
            # Windows readers may briefly keep error.log open after the child
            # exits. Retry only the sharing violation, outside the session lock.
            for delay in (.02, .05, .1, .2):
                try:
                    self.temp.cleanup()
                    return
                except PermissionError as exc:
                    if getattr(exc, "winerror", None) != 32:
                        raise
                    time.sleep(delay)
            self.temp.cleanup()

    def close(self):
        try:
            self.stop()
            if self.proc:
                self.proc.wait()
        finally:
            self._close_pipes()
            try:
                self.release_files()
            finally:
                self.closed.set()
