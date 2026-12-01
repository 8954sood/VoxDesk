"""WASAPI live target extraction; hardware callback never executes the model."""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections import deque
from pathlib import Path
import math
import os
import queue
import re
import sys
import threading
import time
from types import SimpleNamespace
import numpy as np
import onnxruntime as ort

from .dsp import (RATE, MODEL_RATE, MicTest, Resample3,
                  SampleBlocks, meter_energy)
from .deepfilter import DeepFilterNet3, DELAYS, HOP as DF_HOP, synthesis_advance
from .voxlock_core import VoxLock, PRECISIONS, SAMPLE, HOP, NFFT, FAST_SYNTHESIS_ADVANCE, LOW_LATENCY_SYNTHESIS_ADVANCE


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    inputs: int
    outputs: int
    api: str
    rate: float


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

    @property
    def use_low_latency_denoise(self):
        return self.low_latency_denoise and self.denoise and self.chunk_ms == 8 and self.buffer_ms == 0

    @property
    def synthesis_advance(self):
        if not self.use_low_latency_denoise:
            return 0
        return LOW_LATENCY_SYNTHESIS_ADVANCE if self.noise_model == "low_latency" else FAST_SYNTHESIS_ADVANCE

    def checked(self):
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


def _sd():
    import sounddevice
    return sounddevice


def _directml_error(exc):
    if not isinstance(exc, UnicodeDecodeError):
        return str(exc).strip() or type(exc).__name__
    # ORT can pass a localized Windows driver message to pybind11 as UTF-8.
    # The native HRESULT survives in the original bytes, even on a Korean PC.
    match = re.search(rb"\b(?:0x)?(887a[0-9a-f]{4})\b", exc.object, re.I)
    if match:
        code = match[1].decode("ascii").upper()
        if code == "887A0005":
            return "Windows에서 그래픽 장치를 사용할 수 없습니다 (DXGI_ERROR_DEVICE_REMOVED, 0x887A0005)."
        return f"그래픽 장치 오류 (HRESULT 0x{code})."
    return "DirectML 오류 메시지를 해석할 수 없습니다."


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
    if name.casefold().endswith("(vb-audio point)"):
        return 96
    if re.search(r"\(virtual cable \d+\)$", name, re.I):
        return 240
    return None


def _device_rows(sd):
    hosts = sd.query_hostapis()
    out = []
    for index, d in enumerate(sd.query_devices()):
        api = hosts[d["hostapi"]]["name"]
        if sys.platform == "win32" and "WASAPI" not in api.upper():
            if not ("WDM-KS" in api.upper() and d["max_output_channels"] >= 2
                    and _ks_render_period(d["name"])):
                continue
        if d["max_input_channels"] or d["max_output_channels"]:
            out.append(Device(index, d["name"], d["max_input_channels"],
                              d["max_output_channels"], api, d["default_samplerate"]))
    return out


def gpu_available():
    return "DmlExecutionProvider" in ort.get_available_providers()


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


def score_reference(audio):
    """Choose a clean 3 s sample; don't concatenate discontinuous takes."""
    x = np.asarray(audio, dtype=np.float32)[:MODEL_RATE * 40]
    if len(x) < SAMPLE:
        raise ValueError("레퍼런스는 실제로 말한 음성이 담긴 3초 이상이어야 합니다.")
    best = None
    stride = MODEL_RATE // 4
    starts = list(range(0, len(x) - SAMPLE + 1, stride))
    if starts[-1] != len(x) - SAMPLE:
        starts.append(len(x) - SAMPLE)
    for i in starts:
        y = x[i:i + SAMPLE]
        rms = np.sqrt(np.mean(y.reshape(-1, 320) ** 2, axis=1) + 1e-12)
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


def prepare_reference(paths):
    ranked, errors = [], []
    for path in list(paths)[:8]:
        try:
            ranked.append(score_reference(read_audio(path)))
        except Exception as e:
            errors.append(str(e))
    if not ranked:
        raise ValueError(errors[0] if errors else "목소리 프로필을 먼저 등록해 주세요.")
    return max(ranked, key=lambda row: row[0])[1]


def create_model(model_dir, config, *, live=False):
    config.checked()
    # Small dynamic recurrent batches: CPU is the conservative Auto default.
    # DML may partition unsupported operators onto CPU; report EP visibility only.
    if config.device == "gpu":
        if not gpu_available():
            raise RuntimeError("DirectML GPU 실행 제공자가 없습니다. Auto 또는 CPU를 선택해 주세요.")
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    fixed = config.chunk_ms * MODEL_RATE // (1000 * HOP) if live and config.device == "gpu" else None
    extra = {"synthesis_advance": config.synthesis_advance} if config.use_low_latency_denoise else {}
    return VoxLock(model_dir, config.precision, config.threads, providers, fixed_frames=fixed, **extra)


def warm_model(model, reference, config):
    """Warm the inference session before touching the mic."""
    warm = model.stream(reference)
    n = config.chunk_ms * 16
    block = np.zeros(n, np.float32)
    pieces = [warm.push(block) for _ in range(max(10, 240 // config.chunk_ms))]
    waveform = np.concatenate(pieces)
    if not len(waveform) or not np.isfinite(waveform).all():
        raise RuntimeError("모델 자체 테스트에 실패했습니다.")


def _gain(x, db):
    return x * np.float32(10 ** (db / 20))


class FixedVoice:
    """Optional pre-roll updates recurrence. No reference output can leave this wrapper."""
    def __init__(self, model, ref, prewarm):
        self.inner = model.stream(ref)
        self.skip = 0
        if prewarm:
            lead = np.concatenate((ref[-16000:], np.zeros(2000, np.float32)))
            discarded = self.inner.push(lead)
            self.skip = len(lead) - len(discarded)
            frames = getattr(model, "fixed_frames", None)
            max_skip = NFFT - HOP + frames * HOP - 1 if frames else 1024
            if not 0 <= self.skip <= max_skip:
                raise RuntimeError("강력 프리셋 준비 중 음성 정렬 오류가 발생했습니다.")

    def _discard(self, audio):
        n = min(self.skip, len(audio))
        self.skip -= n
        return audio[n:]

    def push(self, audio):
        return self._discard(self.inner.push(audio))

    def flush(self):
        return self._discard(self.inner.flush())

    def finish_file(self):
        return self._discard(self.inner.finish_file())

    def reset(self):
        """Rebase after lost input without re-encoding or playing the reference."""
        self.skip = 0
        self.inner.reset_recurrence()
        self.inner._start()


def probe_directml(model, reference, config, *, clock=time.perf_counter, cancelled=lambda: False):
    """Check an enrolled voice at the live chunk size before opening either audio device."""
    block = config.chunk_ms * MODEL_RATE // 1000
    settling = 6
    measured = max(20, 800 // config.chunk_ms)
    blocks = reference[:len(reference) // block * block].reshape(-1, block)
    # The most energetic contiguous excerpt avoids leading silence in enrollment.
    energies = np.mean(blocks**2, axis=1)
    first = int(np.convolve(energies, np.ones(settling + measured), mode="valid").argmax())
    probe = blocks[first:first + settling + measured]
    if cancelled():
        raise InterruptedError("DirectML 준비가 취소됐어요.")
    stream = FixedVoice(model, reference, config.prewarm)
    outputs, durations = [], []
    for index, chunk in enumerate(probe):
        if cancelled():
            raise InterruptedError("DirectML 준비가 취소됐어요.")
        started = clock()
        output = stream.push(chunk)
        duration = clock() - started
        if not np.isfinite(output).all():
            raise RuntimeError("DirectML 시작 검사에서 유효하지 않은 출력이 나왔어요.")
        if index >= settling:
            if len(output) != block:
                raise RuntimeError("DirectML 시작 검사에서 분리 출력의 청크 길이가 맞지 않아요.")
            outputs.append(output)
            durations.append(duration)
    audio = np.concatenate(outputs)
    signal_floor = max(.0001, .01 * float(np.sqrt(np.mean(probe[settling:]**2))))
    if np.sqrt(np.mean(audio.astype(np.float64)**2)) < signal_floor:
        raise RuntimeError("DirectML 시작 검사에서 유효한 분리 음성이 나오지 않았어요.")
    mean_ms = 1000 * np.mean(durations)
    p90_ms = 1000 * np.percentile(durations, 90)
    max_ms = 1000 * max(durations)
    if mean_ms > .9 * config.chunk_ms or p90_ms > 1.5 * config.chunk_ms or max_ms > 85:
        raise RuntimeError(f"DirectML 실시간 처리 지연 (평균 {mean_ms:.1f} ms, "
                           f"90백분위 {p90_ms:.1f} ms, 최대 {max_ms:.1f} ms, 청크 {config.chunk_ms} ms)")


def _resamplers(config):
    """Keep the same filter pair in live startup, recovery and file tests."""
    return Resample3(False, clarity=config.clarity), Resample3(True, clarity=config.clarity)


def file_separate(input_path, reference_paths, model_dir, config, *, cancel=None, output_rate=MODEL_RATE):
    if output_rate not in (MODEL_RATE, RATE):
        raise ValueError("지원하지 않는 테스트 출력 샘플레이트입니다.")
    raw = read_audio(input_path, RATE)
    ref = prepare_reference(reference_paths)
    return _separate_samples(raw, ref, model_dir, config, cancel=cancel, output_rate=output_rate)


def _separate_samples(raw, ref, model_dir, config, *, output_rate, cancel=None):
    """Process one continuous, already decoded 48 kHz signal with one voice."""
    import soxr
    if config.use_low_latency_denoise and config.device == "gpu":
        # The 8 ms file path has exactly one recurrent frame per invocation.
        # Giving DirectML that same static shape avoids dynamic dispatch overhead.
        vl = create_model(model_dir, config, live=True)
    else:
        vl = create_model(model_dir, config)
    down, up = _resamplers(config)
    delay = up.delay + down.delay
    gained = _gain(raw, config.input_gain_db)
    if config.denoise:
        filtered = []
        with DeepFilterNet3(config.noise_model, fast_synthesis=config.use_low_latency_denoise) as reducer:
            for start in range(0, len(gained), RATE):
                if cancel is not None and cancel():
                    raise InterruptedError("파일 테스트를 취소했습니다.")
                filtered.append(reducer.process(gained[start:start + RATE]))
            filtered.append(reducer.flush())
        gained = np.concatenate(filtered)
    model_input = down.process(np.pad(gained, (0, delay)))
    ss = FixedVoice(vl, ref, config.prewarm)
    block = config.chunk_ms * 16
    parts = []
    for i in range(0, len(model_input), block):
        if cancel is not None and cancel():
            raise InterruptedError("파일 테스트를 취소했습니다.")
        parts.append(up.process(ss.push(model_input[i:i+block])))
    parts.append(up.process(ss.finish_file() if config.use_low_latency_denoise else ss.flush()))
    sep = np.concatenate(parts)[delay:delay+len(raw)]
    if len(sep) != len(raw) or not np.isfinite(sep).all():
        raise RuntimeError("모델이 잘못된 값을 반환했습니다.")
    if output_rate != RATE:
        raw, sep = (soxr.resample(x, RATE, output_rate) for x in (raw, sep))
    return raw, np.clip(_gain(sep, config.output_gain_db), -.98, .98).astype(np.float32)


def _offset(time_info, attr, fallback):
    try:
        current = float(time_info.currentTime)
        remote = float(getattr(time_info, attr))
        if current == 0 or remote == 0:
            return fallback
        return float(np.clip(remote - current, -.25, .25))
    except (AttributeError, TypeError, ValueError):
        return fallback


class _Pipeline:
    """One audio generation. Only this instance will ever touch its queues."""
    def __init__(self, model, reference, cfg):
        self.cfg = cfg
        self.stream = FixedVoice(model,reference,cfg.prewarm)
        self.model_name = model.provider
        self.notice = ""
        self.model_run_started = None
        self.model_error = ""
        self.model_debt = 0.
        self.fixed_frames = getattr(model, 'fixed_frames', None)
        self.processing_ms = deque(maxlen=4096)
        self.inference_ms = deque(maxlen=4096)
        self.capture_frames = deque(maxlen=4096)
        self.playout_frames = deque(maxlen=4096)
        self.capture_period_ms = deque(maxlen=4096)
        self.playout_period_ms = deque(maxlen=4096)
        self.capture_age_ms = deque(maxlen=4096)
        self.dac_lead_ms = deque(maxlen=4096)
        self.latencies = deque(maxlen=4096)
        self.queue_wait_ms = deque(maxlen=4096)
        self.generated_samples = self.played_samples = self.stale_output_samples = 0
        self.rendered_samples = 0
        self.starved_samples = 0
        self.buffer_dropped_samples = self.reset_output_samples = 0
        self.captured_samples = self.requested_samples = self.empty_callbacks = 0
        self.input_energy = self.output_energy = 0.
        self._last_capture = self._last_playout = None
        self.stop_event = threading.Event()
        self.fault = threading.Event()
        self.reason = ""
        self.pending = queue.Queue(maxsize=24)
        self.output = SampleBlocks(RATE // 6)
        self.lock = threading.Lock()
        self.audio_in = self.audio_out = None
        self.output_backend = {"backend": "unopened"}
        self.input_backend = {"backend": "unopened"}
        self.worker = None
        self.armed = False
        self.ready = False
        self.created = time.perf_counter()
        self.input_seen = self.output_seen = self.created
        self.input_db = self.output_db = -90.
        self.latency_ms = None
        self.input_discarded = self.output_discarded = 0
        self.capture_overflows = self.output_underflows = self.underruns = 0
        self.input_pos = 0
        self.epoch = 0
        self.overruns = 0
        self.capture_clock = (0,self.created)
        self.capture_clock_ahead_blocks = 0
        self.test = None
        self.output_scratch = np.empty(RATE // 4 + 1, dtype=np.float32)
        base_age = max(.085, .060 + cfg.chunk_ms / 1000 + cfg.buffer_ms / 1000)
        self.inference_debt_limit = base_age + (.020 if cfg.denoise else 0.)
        # Source timestamps include model lookahead and the unfinished 10 ms hop.
        filter_delay = DELAYS[cfg.noise_model] - synthesis_advance(cfg.noise_model, cfg.use_low_latency_denoise)
        self.max_age = base_age + ((filter_delay + DF_HOP - 1) / RATE if cfg.denoise else 0.)
        # Fixed ONNX batches retain up to (batch - one hop) more source audio
        # than the dynamic CPU graph. This is algorithmic age, not queued audio.
        # Keep the output capacity and user buffer unchanged; still reject a
        # genuinely late result (including a fast result after an input backlog).
        self.max_age += max(0, (self.fixed_frames or 1) - 1) * HOP / MODEL_RATE
        self.ig = np.float32(10 ** (cfg.input_gain_db / 20))
        self.og = np.float32(10 ** (cfg.output_gain_db / 20))

    def fail(self, reason):
        self.armed = False
        self.reason = str(reason)
        self.fault.set()

    def capture(self, indata, frames, timing, status):
        now = time.perf_counter()
        self.capture_frames.append(frames)
        if self._last_capture is not None:
            self.capture_period_ms.append(1000 * (now - self._last_capture))
        self._last_capture = now
        self.input_seen = now
        if not self.armed or self.stop_event.is_set():
            return
        if status and getattr(status,"input_overflow",False):
            with self.lock:
                self.capture_overflows += 1
            self.fail("마이크 입력이 밀렸습니다. 다시 연결하는 중입니다.")
            return
        stamp = now + _offset(timing, "inputBufferAdcTime", -frames / RATE)
        if stamp > now + .001:
            self.capture_clock_ahead_blocks += 1
            # Some WASAPI microphone drivers report the next period instead of
            # this packet's first sample. Never use future audio as the time origin.
            stamp = now - frames / RATE
        self.capture_age_ms.append(1000*(now-stamp))
        x = np.array(indata[:,0], dtype=np.float32, copy=True)
        start_pos = self.input_pos
        self.input_pos += frames
        self.captured_samples += frames
        self.capture_clock = (self.input_pos, stamp + frames/RATE)
        self.input_db, energy = meter_energy(x)
        self.input_energy += energy
        with self.lock:
            if self.test:
                self.test.write("raw",x,stamp)
        if not np.isfinite(x).all():
            self.fail("입력 장치가 잘못된 값을 보냈습니다.")
            return
        try:
            self.pending.put_nowait((self.epoch,start_pos,x))
        except queue.Full:
            # A late model must not wedge the virtual mic or replay stale audio.
            # Atomically invalidate the old worker output, drop pending input and
            # restart on the latest block with the SAME fixed voice.
            with self.lock:
                self.epoch += 1
                self.overruns += 1
                self.output_discarded += self.output.size
                self.reset_output_samples += self.output.size
                self.output.clear()
                self.ready = False
                while True:
                    try:
                        _, _, held = self.pending.get_nowait()
                        self.input_discarded += len(held)
                    except queue.Empty:
                        break
            self.pending.put_nowait((self.epoch,start_pos,x))

    def playout(self, outdata, frames, timing, status):
        now = time.perf_counter()
        self.playout_frames.append(frames)
        if self._last_playout is not None:
            self.playout_period_ms.append(1000 * (now - self._last_playout))
        self._last_playout = now
        self.output_seen = now
        outdata.fill(0)
        if not self.armed or self.stop_event.is_set():
            self.output_db = -90.
            return
        self.requested_samples += frames
        delivered = False
        stamp = now + _offset(timing, "outputBufferDacTime", 0.0)
        self.dac_lead_ms.append(1000*(stamp-now))
        if frames + 1 > len(self.output_scratch):
            self.fail("오디오 장치의 버퍼가 허용 범위를 초과했습니다.")
            return
        with self.lock:
            if not self.armed:
                self.output_db = -90.
                return
            oldest = self.output.oldest()
            if status and getattr(status, "output_underflow", False):
                self.output_underflows += 1
                self.output_discarded += self.output.size
                self.reset_output_samples += self.output.size
                self.output.clear()
                self.ready = False
                oldest = None
            if oldest is not None and stamp - oldest > self.max_age:
                excess = round((stamp - oldest - self.max_age + .004) * RATE)
                dropped = self.output.discard(excess)
                self.stale_output_samples += dropped
                self.output_discarded += dropped
                oldest = self.output.oldest()
            target = int(self.cfg.buffer_ms * RATE / 1000)
            if not self.ready and self.output.size >= frames + target:
                start_ready = True
                batch = (self.fixed_frames or 0) * HOP * 3
                ready_at = self.output.oldest_ready()
                if ready_at is not None and self.output.size < batch:
                    # STFT centre cropping makes the first fixed packet short.
                    # Starting immediately can exhaust it before the next full
                    # packet even when inference meets every deadline. Align
                    # its runway with the batch cadence, without enlarging the
                    # steady-state buffer or throwing away the first syllable.
                    pause = (batch-self.output.size+max(frames,target)) / RATE
                    start_ready = now-ready_at >= pause
                self.ready = start_ready
            if self.ready:
                # Drift correction: consume 1 extra/missing sample only at high/low queue edges.
                # Resampling over the callback avoids a hard discontinuity.
                n = frames
                band = max(384, int(self.cfg.chunk_ms * RATE / 1000))
                high = frames + target + band * 2
                if self.output.size > high:
                    n += 1
                elif self.output.size == frames - 1 and frames > 8:
                    n -= 1
                short = self.output.size < n
                if short:
                    self.underruns += 1
                    n = min(frames,self.output.size)
                    self.starved_samples += frames-n
                if n:
                    buf = self.output_scratch[:n]
                    ready_at = self.output.oldest_ready()
                    if ready_at is not None:
                        self.queue_wait_ms.append(max(0., (stamp-ready_at) * 1000))
                    self.output.read(buf, n)
                    if short:
                        # A callback can miss just part of one hop. Deliver its
                        # valid separated prefix now, then leave the shortfall
                        # muted. Clearing it and re-priming loses an entire
                        # extra packet and can turn a small gap into starvation.
                        outdata[:n] = buf[:,None]
                        self.rendered_samples += n
                    elif n == frames:
                        w = buf
                    else:
                        w = np.interp(np.linspace(0, n-1, frames), np.arange(n), buf)
                    if not short:
                        outdata[:] = w[:,None]  # VB-CABLE is often stereo.
                        self.rendered_samples += frames
                    delivered = True
                    self.played_samples += n
                    if oldest is not None:
                        raw = max(0., (stamp-oldest) * 1000)
                        self.latencies.append(raw)
                        self.latency_ms = raw if self.latency_ms is None else .85*self.latency_ms+.15*raw
            if not delivered:
                self.empty_callbacks += 1
            self.output_db, energy = meter_energy(outdata[:,0])
            self.output_energy += energy
            if self.test:
                self.test.write("proc",outdata[:,0],stamp)

    def process(self, reducer=None):
        down, up = _resamplers(self.cfg)
        block = self.cfg.chunk_ms * 16
        fifo = np.zeros(0, np.float32)
        out_pos = 0
        epoch = None
        try:
            if reducer is None and self.cfg.denoise:
                reducer = DeepFilterNet3(self.cfg.noise_model, fast_synthesis=self.cfg.use_low_latency_denoise)
            while not self.stop_event.is_set() and not self.fault.is_set():
                try:
                    chunk_epoch, pos, x = self.pending.get(timeout=.1)
                except queue.Empty:
                    continue
                if chunk_epoch != self.epoch:
                    with self.lock:
                        self.input_discarded += len(x)
                    continue
                if epoch != chunk_epoch:
                    if epoch is not None:
                        self.stream.reset()
                        down, up = _resamplers(self.cfg)
                        discarded = len(fifo) * 3
                        if reducer is not None:
                            discarded += reducer.pending_samples
                            reducer.reset()
                        with self.lock:
                            self.input_discarded += discarded
                        fifo = np.empty(0,np.float32)
                    epoch, out_pos = chunk_epoch,pos
                mic = x if self.ig == 1 else x * self.ig
                if reducer is not None:
                    mic = reducer.process(mic)
                samples = down.process(mic)
                fifo = np.concatenate((fifo, samples)) if fifo.size else samples
                # A fixed Stream already waits for a complete ONNX batch. A
                # second chunk-size gate here delays it by up to another batch.
                # Feed partial chunks immediately; never pad recurrent input.
                eager = self.fixed_frames is not None or self.cfg.use_low_latency_denoise
                while (len(fifo) >= (1 if eager else block) and epoch == self.epoch and
                       not self.stop_event.is_set() and not self.fault.is_set()):
                    n = min(len(fifo), block)
                    y = self._infer(fifo[:n])
                    fifo = fifo[n:]
                    if not len(y):
                        continue
                    y = up.process(y)
                    if not np.isfinite(y).all():
                        raise FloatingPointError("후처리 결과에 유효하지 않은 샘플이 있습니다.")
                    if self.og != 1:
                        y *= self.og
                    np.clip(y, -.98, .98, out=y)
                    self.generated_samples += len(y)
                    cap_pos, cap_time = self.capture_clock
                    attrib = cap_time - (cap_pos - out_pos + down.delay + up.delay) / RATE
                    out_pos += len(y)
                    with self.lock:
                        if not self.armed or self.stop_event.is_set() or self.fault.is_set():
                            self.output_discarded += len(y)
                            self.reset_output_samples += len(y)
                            continue
                        if epoch == self.epoch:
                            dropped = self.output.append(y,attrib,time.perf_counter())
                            self.buffer_dropped_samples += dropped
                            self.output_discarded += dropped
                        else:
                            self.output_discarded += len(y)
                            self.reset_output_samples += len(y)
        except Exception as e:
            self.fail(f"음성 분리 처리 오류: {e}")
        finally:
            if reducer is not None:
                reducer.close()

    def _infer(self, chunk):
        started = time.perf_counter()
        directml = self.model_name == "DmlExecutionProvider"
        if directml:
            self.model_run_started = time.perf_counter()
        try:
            y = self.stream.push(chunk)
            if len(y) and not np.isfinite(y).all():
                raise FloatingPointError("모델 출력에 유효하지 않은 샘플이 있습니다.")
            return y
        except Exception as exc:
            if directml:
                self.model_error = f"DirectML 추론 오류: {_directml_error(exc)}"
            raise
        finally:
            elapsed_ms = 1000 * (time.perf_counter() - started)
            self.processing_ms.append(elapsed_ms)
            # Empty pushes can just accumulate STFT context, with no ONNX Run.
            self.inference_ms.extend(getattr(self.stream.inner, 'last_inference_ms', [elapsed_ms]))
            if directml:
                elapsed = time.perf_counter() - self.model_run_started
                budget = len(chunk) / MODEL_RATE
                # Fast chunks can absorb a transient spike; sustained delay accumulates.
                self.model_debt = max(0., self.model_debt + elapsed - budget)
                self.model_run_started = None

    def open_output(self, outlet, *, callback=None, backend="auto"):
        """Use the low-period shared output for supported low-latency configurations."""
        if backend not in ("auto", "portaudio", "wasapi"):
            raise ValueError("Unknown output backend")
        sd = _sd()
        callback = callback or self.playout
        if "WDM-KS" in outlet.api.upper():
            if backend == "wasapi":
                raise ValueError("WASAPI 출력을 사용하려면 CABLE Input을 선택해 주세요.")
            # The PortAudio KS backend may return unusable DAC timestamps.
            # Estimate DAC lead from the negotiated stream latency in the callback clock.
            period = _ks_render_period(outlet.name)
            if period is None:
                raise ValueError("지원되지 않는 WDM-KS 출력 장치입니다.")
            lead = period / RATE
            def render(data, frames, timing, status):
                now = time.perf_counter()
                callback(data, frames, SimpleNamespace(currentTime=now, outputBufferDacTime=now + lead), status)
            channels = min(outlet.outputs, 2)
            if self.cfg.use_low_latency_denoise and self.cfg.device == "gpu" and self.cfg.precision == "fp32":
                from . import vbcable
                if vbcable.is_ks_render(outlet):
                    connected = {d.index: d for d in devices()}
                    _, capture = vbcable.endpoints(connected)
                    if len(capture) == 1 and connected[capture[0]].inputs == 1:
                        channels = 1
            args = dict(device=outlet.index, callback=render, samplerate=RATE, blocksize=0,
                        dtype="float32", latency=lead)
            fallback = ""
            try:
                stream = sd.OutputStream(channels=channels, **args)
            except Exception as exc:
                if channels != 1 or outlet.outputs < 2:
                    raise
                channels = 2
                fallback = f"모노 출력을 열 수 없어 같은 장치의 스테레오 출력을 사용합니다. {exc}"
                stream = sd.OutputStream(channels=channels, **args)
            lead = float(stream.latency)
            self.output_backend = {"backend": "WDM-KS", "channels": channels, "requested_frames": period, "stream_latency_s": lead,
                                   "clock": "callback + reported output latency"}
            if fallback:
                self.output_backend["fallback_reason"] = fallback
                self.notice = f"{self.notice} / {fallback}" if self.notice else fallback
            return stream
        cfg = self.cfg
        cpu = cfg.device != "gpu"
        compatible = ((cfg.chunk_ms == 8 and (cpu or cfg.denoise)) or
                      (cfg.chunk_ms == 16 and cpu and cfg.denoise))
        native = (cfg.short_output_period and sys.platform == "win32" and "WASAPI" in outlet.api.upper()
                  and cfg.precision == "int8" and cfg.buffer_ms == 0 and compatible)
        if backend == "wasapi" or (backend == "auto" and native):
            try:
                from .wasapi import SharedOutput
                # VAC Lite advertises a 1 ms shared period that can distort
                # the signal with its default cable interrupt interval.
                vac = outlet.name.casefold().endswith("(virtual audio cable)")
                output = SharedOutput(name=outlet.name, samplerate=RATE,
                    channels=min(outlet.outputs,2),callback=callback,on_error=self.fail,
                    period_frames=240 if vac else 0, target_periods=1 if vac else 2)
                self.output_backend = output.info
                return output
            except (OSError, ValueError, TimeoutError) as exc:
                if backend == "wasapi":
                    raise
                self._output_fallback(exc)
        extra = sd.WasapiSettings(exclusive=False, auto_convert=True) if sys.platform == "win32" else None
        self.output_backend = {"backend":"PortAudio", **(
            {"fallback_reason":self.output_backend["fallback_reason"]}
            if "fallback_reason" in self.output_backend else {})}
        return sd.OutputStream(device=outlet.index,channels=min(outlet.outputs,2),callback=callback,
            samplerate=RATE,blocksize=0,dtype="float32",latency="low",extra_settings=extra)

    def _output_fallback(self, reason):
        reason = (str(reason).strip() or type(reason).__name__).splitlines()[0][:180]
        self.output_backend = {"backend":"PortAudio", "fallback_reason":reason}
        notice = f"짧은 공유 주기 → 기본 오디오 출력 · {reason}"
        self.notice = f"{self.notice} / {notice}" if self.notice else notice

    def open(self, inlet, outlet, *, output_backend="auto"):
        sd = _sd()
        extra = sd.WasapiSettings(exclusive=False, auto_convert=True) if sys.platform == "win32" else None
        # Input and output use separate WASAPI clocks. Use the host's callback period.
        args = dict(samplerate=RATE, blocksize=0, dtype="float32", latency="low", extra_settings=extra)
        reducer = DeepFilterNet3(self.cfg.noise_model, fast_synthesis=self.cfg.use_low_latency_denoise) if self.cfg.denoise else None
        try:
            self.audio_out = self.open_output(outlet,backend=output_backend)
            self.audio_in = sd.InputStream(device=inlet.index, channels=1, callback=self.capture, **args)
            self.input_backend = {"backend":"PortAudio shared"}
            self.worker = threading.Thread(target=self.process, args=(reducer,), name="VoxDesk inference", daemon=True)
            self.worker.start()
            reducer = None  # worker owns this state
            self.input_seen = self.output_seen = time.perf_counter()
            try:
                self.audio_out.start()
            except Exception as exc:
                if output_backend != "auto" or self.output_backend["backend"] != "IAudioClient3":
                    raise
                self.audio_out.close()
                self._output_fallback(exc)
                self.audio_out = self.open_output(outlet,backend="portaudio")
                self.audio_out.start()
            self.audio_in.start()
        except BaseException:
            if reducer is not None:
                reducer.close()
            self.close()
            raise

    def close(self):
        self.armed = False
        self.stop_event.set()
        for obj in (self.audio_in,self.audio_out):
            if obj is not None:
                try:
                    obj.abort(ignore_errors=True)
                except Exception:
                    pass
                try:
                    obj.close(ignore_errors=True)
                except Exception:
                    pass
        if self.worker is not None:
            self.worker.join(timeout=.6)

    def stalled(self):
        if self.fault.is_set():
            return self.reason
        now = time.perf_counter()
        if now - min(self.input_seen,self.output_seen) > 1.4:
            return "장치 신호가 끊겼습니다. 출력 음소거 상태로 재연결합니다."
        return ""

    def directml_problem(self):
        started = self.model_run_started
        if started is not None and time.perf_counter() - started > .45:
            return "DirectML 추론이 응답하지 않아요."
        if self.model_debt > self.inference_debt_limit:
            return "DirectML이 실시간 청크 처리 속도를 따라가지 못했어요."
        return self.model_error

    def losses(self):
        with self.lock:
            return dict(input_discarded=self.input_discarded, output_discarded=self.output_discarded,
                        capture_overflows=self.capture_overflows, output_underflows=self.output_underflows,
                        underruns=self.underruns)

    def diagnostics(self):
        """Bounded metadata only; silent but valid samples count as delivered."""
        with self.lock:
            result = dict(provider=self.model_name, notice=self.notice,
                          output_backend=dict(self.output_backend),
                          input_backend=dict(self.input_backend),
                          capture_clock_ahead_blocks=self.capture_clock_ahead_blocks,
                          statistics_window=4096,
                          generated_samples=self.generated_samples, played_samples=self.played_samples,
                          rendered_samples=self.rendered_samples,
                          zero_filled_samples=self.requested_samples-self.rendered_samples,
                          starved_samples=self.starved_samples,
                          captured_samples=self.captured_samples, requested_samples=self.requested_samples,
                          input_rms=float(np.sqrt(self.input_energy/max(1,self.captured_samples))),
                          output_rms=float(np.sqrt(self.output_energy/max(1,self.requested_samples))),
                          stale_output_samples=self.stale_output_samples, empty_callbacks=self.empty_callbacks,
                          buffer_dropped_samples=self.buffer_dropped_samples,
                          reset_output_samples=self.reset_output_samples,
                          source_age_limit_ms=1000*self.max_age,
                          output_queue_samples=self.output.size, input_queue_blocks=self.pending.qsize(),
                          filter_synthesis_advance_ms=1000 * synthesis_advance(self.cfg.noise_model, self.cfg.use_low_latency_denoise) / RATE,
                          noise_model=self.cfg.noise_model if self.cfg.denoise else None,
                          noise_filter="deepfilternet3" if self.cfg.denoise else "off",
                          synthesis_advance_ms=1000 * getattr(self.stream.inner, "synthesis_advance", 0) / MODEL_RATE,
                          speaker_on_gpu=getattr(self.stream.inner, "binding", None) is not None,
                          speaker_binding_notice=getattr(self.stream.inner, "binding_notice", ""),
                          fault=self.reason, directml_problem=self.directml_problem())
            windows = {name: list(getattr(self, attr)) for name, attr in (
                ("inference_ms", "inference_ms"), ("latency_ms", "latencies"),
                ("processing_ms", "processing_ms"), ("queue_wait_ms", "queue_wait_ms"),
                ("capture_age_ms", "capture_age_ms"), ("dac_lead_ms", "dac_lead_ms"),
                ("capture_frames", "capture_frames"), ("playout_frames", "playout_frames"),
                ("capture_period_ms", "capture_period_ms"), ("playout_period_ms", "playout_period_ms"))}
        # Never hold the playout lock while sorting thousands of timing samples.
        for name, values in windows.items():
            if values:
                median, p95, p99 = map(float, np.percentile(values, [50, 95, 99]))
                result[name] = dict(count=len(values), p50=median, p95=p95, p99=p99, max=max(values))
            else:
                result[name] = None
        result.update(self.losses())
        return result


class LiveEngine:
    DIRECTML_START_TIMEOUT = 12.0

    def __init__(self, model_dir, *, output_backend="auto"):
        self.models = Path(model_dir)
        self.output_backend = output_backend
        self._lock = threading.RLock()
        self._generation = 0
        self._active = None
        self._testing = None
        self._state = "stopped"
        self._error = ""
        self._gpu_preparation = None
        self._gpu_worker = None
        self._retired_losses = {}

    def _prepare_directml(self, reference, config, epoch, model):
        result = queue.Queue(maxsize=1)
        cancelled = threading.Event()

        def prepare():
            try:
                live = model if model is not None else create_model(self.models, config, live=True)
                probe_directml(live, reference, config, cancelled=cancelled.is_set)
                if not cancelled.is_set():
                    result.put((_Pipeline(live, reference, config), live))
            except Exception as exc:
                result.put(exc)

        with self._lock:
            if self._generation != epoch:
                raise InterruptedError("DirectML 준비가 취소됐어요.")
            if any(t is not None and t.is_alive() for t in (self._gpu_preparation, self._gpu_worker)):
                raise RuntimeError("이전 DirectML 작업이 아직 끝나지 않았어요.")
            self._gpu_preparation = threading.Thread(target=prepare, name="VoxDesk DirectML preparation",
                                                     daemon=True)
            self._gpu_preparation.start()
        deadline = time.monotonic() + self.DIRECTML_START_TIMEOUT
        try:
            while True:
                with self._lock:
                    if self._generation != epoch:
                        raise InterruptedError("DirectML 준비가 취소됐어요.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("DirectML 준비가 제한 시간 안에 끝나지 않았어요.")
                try:
                    prepared = result.get(timeout=min(.05, remaining))
                except queue.Empty:
                    continue
                if isinstance(prepared, Exception):
                    raise prepared
                return prepared
        finally:
            # An in-flight native Run may finish later. This thread never opens devices.
            cancelled.set()

    def _prepare_pipeline(self, reference, config, epoch, *, model=None, fallback=""):
        if config.device == "gpu" and not fallback:
            try:
                return self._prepare_directml(reference, config, epoch, model)
            except InterruptedError:
                raise
            except Exception as exc:
                fallback = _directml_error(exc)
        with self._lock:
            if self._generation != epoch:
                raise InterruptedError("음성 분리 준비가 취소됐어요.")
        if fallback:
            config = replace(config, device="cpu")
            model = None
        if model is None:
            model = create_model(self.models, config)
            warm_model(model, reference, config)
        p = _Pipeline(model, reference, config)
        if fallback:
            p.notice = f"DirectML → CPU 분리 · {fallback.splitlines()[0][:180]}"
        return p, model

    def start(self, input_index, output_index, reference_paths, config, *, expected=None):
        config.checked()
        self.stop()
        with self._lock:
            epoch = self._generation
            self._state = "starting"
            self._error = ""
        p = None
        try:
            chosen = {d.index:d for d in devices()}
            i, o = chosen.get(input_index), chosen.get(output_index)
            if not i or not i.inputs or not o or not o.outputs or input_index == output_index:
                raise ValueError("물리 마이크와 별도의 가상 출력 장치를 선택해 주세요.")
            if expected is not None and (i.name, i.api, o.name, o.api) != tuple(expected):
                raise ValueError("장치 목록이 바뀌었습니다. 새로 고친 다음 다시 선택해 주세요.")
            if sys.platform == "win32" and "cable output" in i.name.casefold():
                raise ValueError("CABLE Output은 입력 마이크가 아닙니다. 물리 마이크를 선택해 주세요.")
            reference = prepare_reference(reference_paths)
            p, model = self._prepare_pipeline(reference, config, epoch)
            with self._lock:
                if self._generation != epoch:
                    return
            p.open(i,o,output_backend=self.output_backend)
            with self._lock:
                if self._generation == epoch:
                    p.armed = True
                    if p.cfg.device == "gpu":
                        self._gpu_worker = p.worker
                    self._active = p
                    self._state = "running"
                    t = threading.Thread(target=self._watch,
                                         args=(epoch,p,model,reference,i,o),
                                         name="VoxDesk device monitor",daemon=True)
                    t.start()
                    return
            p.close()
        except Exception as e:
            if p:
                p.close()
            with self._lock:
                if self._generation != epoch:
                    return
                self._state = "error"
                self._error = str(e)
            raise

    def _watch(self, epoch, p, model, reference, want_in, want_out):
        while True:
            time.sleep(.24)
            with self._lock:
                if self._generation != epoch:
                    return
            gpu_problem = p.directml_problem()
            reason = gpu_problem or p.stalled()
            if not reason:
                continue
            p.armed = False
            with self._lock:
                if self._generation != epoch:
                    return
                self._state, self._error = "recovering",reason
                self._active = None
                for name, count in p.losses().items():
                    self._retired_losses[name] = self._retired_losses.get(name, 0) + count
            p.close()
            notice = p.notice
            config = p.cfg
            if config.device == "gpu" and p.worker is not None and p.worker.is_alive():
                gpu_problem = gpu_problem or "이전 DirectML 추론이 아직 끝나지 않았어요."
            tries = 0
            while True:
                time.sleep(min(.5 + .25*tries, 2.0))
                with self._lock:
                    if self._generation != epoch:
                        return
                try:
                    rows = devices(refresh=True) if sys.platform=="win32" else devices()
                    def find(old,attr):
                        hits = [x for x in rows if (x.name,x.api)==(old.name,old.api) and getattr(x,attr)]
                        if len(hits)==1:
                            return hits[0]
                        return next((x for x in hits if x.index==old.index),None)
                    i,o = find(want_in,"inputs"),find(want_out,"outputs")
                    if not i or not o:
                        raise RuntimeError("선택한 장치가 아직 연결되지 않았습니다.")
                except Exception:
                    tries += 1
                    continue
                try:
                    candidate, recovered_model = self._prepare_pipeline(
                        reference, config, epoch, model=model, fallback=gpu_problem)
                except Exception as exc:
                    with self._lock:
                        if self._generation == epoch:
                            self._state, self._error = "error", str(exc)
                    return
                candidate.notice = candidate.notice or notice
                model, config, notice, gpu_problem = recovered_model, candidate.cfg, candidate.notice, ""
                with self._lock:
                    if self._generation != epoch:
                        return
                try:
                    candidate.open(i,o,output_backend=self.output_backend)
                    with self._lock:
                        if self._generation == epoch:
                            candidate.armed = True
                            if candidate.cfg.device == "gpu":
                                self._gpu_worker = candidate.worker
                            self._active = p = candidate
                            self._state, self._error = "running",""
                            break
                    candidate.close()
                    return
                except Exception:
                    candidate.close()
                    tries += 1

    def stop(self):
        with self._lock:
            self._generation += 1
            p, self._active = self._active,None
            self._state, self._error = "stopped",""
            self._retired_losses = {}
            if p is not None:
                p.armed = False
        if p is not None:
            p.close()

    def status(self):
        with self._lock:
            p = self._active
            result = dict(state=self._state, error=self._error, provider="", notice="", latency_ms=None,
                          input_db=-90., output_db=-90., input_discarded=0, output_discarded=0,
                          capture_overflows=0, output_underflows=0, underruns=0)
            result.update(self._retired_losses)
            if p:
                result.update(provider=p.model_name, notice=p.notice, latency_ms=p.latency_ms,
                              capture_clock_ahead=bool(p.capture_clock_ahead_blocks),
                              input_db=p.input_db, output_db=p.output_db)
                for name, count in p.losses().items():
                    result[name] += count
            return result

    def begin_test(self, seconds=10):
        with self._lock:
            p = self._active
            if not p or self._state != "running":
                raise RuntimeError("분리를 시작한 후 마이크 테스트를 실행해 주세요.")
            with p.lock:
                self._testing = (p,MicTest(seconds))
                p.test = self._testing[1]

    def end_test(self):
        with self._lock:
            test, self._testing = self._testing,None
            if test is None:
                return np.zeros(0,np.float32),np.zeros(0,np.float32)
            p, rec = test
            with p.lock:
                p.test = None
                return rec.arrays()
