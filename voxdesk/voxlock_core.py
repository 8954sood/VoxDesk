# Derived from VoxLock core.py, Arbaz Siddiqui (Apache-2.0); changes: local-only model, explicit ONNX providers.
"""VoxLock on onnxruntime: isolate a whole call, or stream a live one chunk by chunk.

Streaming and file mode give the same output: only the LSTM state crosses frames, and it is carried over.
"""
import warnings
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .model_store import PRECISIONS, REPO, REVISION

SR, HOP, NFFT, PAD = 16000, 128, 512, 256
WIN2 = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)).astype(np.float32) ** 2
GAIN = -0.5   # the network returns the caller at about -2x (trained with a scale-invariant loss); this restores the input level

def loud_sample(mix, sec=3.0, within=15.0):
    """The voice sample VoxLock is benchmarked with: the loudest `sec` seconds in the first `within` seconds."""
    seg = np.asarray(mix, np.float32)[: int(within * SR)]
    n = len(seg) // 160
    w = int(sec * SR / 160)
    if n <= w:
        return seg
    e = (seg[: n * 160].reshape(n, 160) ** 2).mean(1)
    st = int(np.convolve(e, np.ones(w), "valid").argmax()) * 160
    return seg[st: st + int(sec * SR)]

SAMPLE = 3 * SR   # the network takes a voice sample of exactly 3 s

def fit_sample(sample):
    """The voice sample as the network takes it: 3 s. A longer sample gives its loudest 3 s in the first 30 s."""
    s = np.asarray(sample, np.float32)
    if len(s) < SAMPLE:
        raise ValueError(f"the voice sample must be at least 3 s long, got {len(s) / SR:.2f} s")
    return s if len(s) == SAMPLE else loud_sample(s, within=30.0)[:SAMPLE]

def load_audio(path):
    """Any file soundfile reads, as 16 kHz mono float32."""
    import soundfile as sf, soxr
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    return (soxr.resample(x, sr, SR) if sr != SR else x).astype(np.float32)

# At 16 kHz this emits 18 ms sooner, retaining 96 samples before the window edge.
FAST_SYNTHESIS_ADVANCE = 288
LOW_LATENCY_SYNTHESIS_ADVANCE = 312


class VoxLock:
    def __init__(self, model_dir, precision="int8", threads=1, providers=None, *, fixed_frames=None,
                 profile_prefix=None, synthesis_advance=0):
        if precision not in PRECISIONS:
            raise ValueError(f"Invalid precision: {precision}")
        if fixed_frames is not None and (type(fixed_frames) is not int or fixed_frames < 1):
            raise ValueError("Invalid fixed live frame count")
        self.fixed_frames = fixed_frames
        if synthesis_advance not in (0, FAST_SYNTHESIS_ADVANCE, LOW_LATENCY_SYNTHESIS_ADVANCE):
            raise ValueError("Unsupported synthesis advance")
        self.synthesis_advance = synthesis_advance
        ort.disable_telemetry_events()
        model_dir = Path(model_dir)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        providers = providers or ["CPUExecutionProvider"]
        names = PRECISIONS[precision]
        for n in names:
            if not (model_dir / f"{n}.onnx").is_file():
                raise FileNotFoundError(f"모델 파일이 없습니다: {n}.onnx")
        self.enroll = ort.InferenceSession(str(model_dir / f"{names[0]}.onnx"), so, providers=["CPUExecutionProvider"])
        if "DmlExecutionProvider" in providers:
            so.enable_mem_pattern = False
        if fixed_frames is not None:
            fixed_samples = NFFT + (fixed_frames - 1) * HOP
            so.add_free_dimension_override_by_name("S", fixed_samples)
        if profile_prefix is not None:
            so.enable_profiling = True
            so.profile_file_prefix = str(profile_prefix)
        self.chunk = ort.InferenceSession(str(model_dir / f"{names[1]}.onnx"), so, providers=providers)
        self.chunk.disable_fallback()
        if providers[0] not in self.chunk.get_providers():
            raise RuntimeError("요청한 추론 장치를 ONNX Runtime에서 초기화하지 못했습니다.")
        self.provider = providers[0]
        inputs = {i.name: i.shape for i in self.chunk.get_inputs()}
        if "context" in inputs:
            raise ValueError("VoxLock ONNX v2 is required.")
        if fixed_frames is not None and inputs["wav"] != [1, fixed_samples]:
            raise ValueError("VoxLock ONNX did not resolve to the fixed live input shape.")
        self.state = tuple(inputs["h"])

    def stream(self, sample):
        """A live stream locked to the voice in `sample` (16 kHz mono, at least 3 s of the caller; a longer sample
        gives its loudest 3 s in the first 30 s)."""
        return Stream(self, fit_sample(sample))

    def isolate(self, audio, sample=None):
        """The whole call in, the caller out, same length. Without `sample`, uses loud_sample(audio); a call shorter
        than 3 s has no voice sample to take, so it comes back unchanged."""
        audio = np.asarray(audio, np.float32)
        if sample is None and len(audio) < SAMPLE:
            warnings.warn("the call is shorter than 3 s, too short for a voice sample; returning it unchanged")
            return audio.copy()
        s = self.stream(loud_sample(audio) if sample is None else sample)
        return np.concatenate([s.push(audio, frames_per_run=100), s.flush()])[: len(audio)]

class Stream:
    def __init__(self, vl, sample):
        self.vl = vl
        self.synthesis_advance = getattr(vl, "synthesis_advance", 0)
        self.voice = dict(zip(("enroll_n", "k", "v"), vl.enroll.run(None, {"enroll": sample[None]})))
        self.binding = None
        self.binding_notice = ""
        if self.synthesis_advance and vl.fixed_frames and getattr(vl, "provider", "") == "DmlExecutionProvider":
            try:
                binding = vl.chunk.io_binding()
                self.device_voice = {name: ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(value), "dml", 0)
                                     for name, value in self.voice.items()}
                for name, value in self.device_voice.items():
                    binding.bind_ortvalue_input(name, value)
                for name in ("frames", "h_out", "c_out"):
                    binding.bind_output(name, "cpu")
                self.binding = binding
            except Exception as exc:
                self.device_voice = {}
                self.binding_notice = str(exc)
        self.h = np.zeros(vl.state, np.float32); self.c = np.zeros_like(self.h)
        self._start()

    def _start(self):
        """A new segment: fresh padding and overlap-add state, same voice and LSTM memory."""
        self.head = np.zeros(0, np.float32)        # first samples, until the start padding can be built
        self.buf = None                            # padded input not yet consumed by a frame
        self.ola = np.zeros(NFFT, np.float32); self.env = np.zeros(NFFT, np.float32)
        self.dropped = 0                           # leading padded samples still to drop from the output
        self.n_in = self.n_out = 0
        self.first_synthesis = True
        self.last_inference_ms = []

    def _run(self, frames_per_run):
        out = []
        fixed = self.vl.fixed_frames
        needed = NFFT + ((fixed or 1) - 1) * HOP
        while self.buf is not None and len(self.buf) >= needed:
            # Wait for complete batches so synthetic padding never advances h/c.
            k = fixed or min(frames_per_run, 1 + (len(self.buf) - NFFT) // HOP)
            seg = self.buf[: (k - 1) * HOP + NFFT]
            started = time.perf_counter()
            if self.binding is None:
                fr, self.h, self.c = self.vl.chunk.run(None, {"wav": seg[None], **self.voice, "h": self.h, "c": self.c})
            else:
                # The speaker is fixed. Rebind each new waveform and recurrent state.
                for name, value in (("wav", seg[None]), ("h", self.h), ("c", self.c)):
                    self.binding.bind_cpu_input(name, value)
                self.vl.chunk.run_with_iobinding(self.binding)
                fr, self.h, self.c = self.binding.copy_outputs_to_cpu()
            self.last_inference_ms.append(1000 * (time.perf_counter() - started))
            ola = np.concatenate([self.ola, np.zeros(k * HOP, np.float32)])
            env = np.concatenate([self.env, np.zeros(k * HOP, np.float32)])
            advance = self.synthesis_advance
            for j in range(k):
                # The first frame also owns the segment onset, before any
                # earlier window could have contributed to these samples.
                start = 0 if j == 0 and self.first_synthesis else advance
                region = slice(j * HOP + start, j * HOP + NFFT)
                ola[region] += fr[0, j, start:]
                env[region] += WIN2[start:]
            done = k * HOP                         # samples no later frame will touch
            region = slice(0 if self.first_synthesis else advance, done + advance)
            self.first_synthesis = False
            y = ola[region] / np.where(env[region] > 1e-11, env[region], 1.0)
            self.ola, self.env = ola[done:], env[done:]
            self.buf = self.buf[done:]
            cut = min(self.dropped, len(y)); self.dropped -= cut
            out.append(y[cut:] * GAIN)
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def push(self, chunk, frames_per_run=100):
        """Return ready isolated audio. Fixed batches can wait up to one extra batch minus one hop."""
        chunk = np.asarray(chunk, np.float32)
        self.last_inference_ms = []
        self.n_in += len(chunk)
        if self.buf is None:
            self.head = np.concatenate([self.head, chunk])
            if len(self.head) <= PAD:
                return np.zeros(0, np.float32)
            self.buf = np.concatenate([self.head[1: PAD + 1][::-1], self.head])  # torch.stft centre padding (reflect)
            self.dropped = PAD
        else:
            self.buf = np.concatenate([self.buf, chunk])
        y = self._run(frames_per_run)
        self.n_out += len(y)
        return y

    def flush(self):
        """End of the call or segment: returns the last samples still held back. A push() after it starts a new
        segment with the same voice."""
        if self.vl.fixed_frames is not None:
            raise RuntimeError("A fixed live stream cannot flush a partial frame batch.")
        return self.finish_file(frames_per_run=100)

    def finish_file(self, frames_per_run=1):
        """Reflect the true end of a file, including a one-frame static graph's tail."""
        if self.vl.fixed_frames not in (None, 1):
            raise RuntimeError("File synthesis requires a dynamic or single-frame graph.")
        if self.buf is None and not len(self.head):
            self._start()
            return np.zeros(0, np.float32)
        if self.buf is None:
            self.buf = np.pad(self.head, (PAD, 0), mode="reflect")
            self.dropped = PAD
        x = np.concatenate([self.buf, self.buf[-PAD - 1: -1][::-1]])  # end padding (reflect)
        nfr = 1 + (len(x) - NFFT) // HOP
        x = np.pad(x, (0, max(0, (nfr - 1) * HOP + NFFT - len(x))))
        self.buf = x
        y = self._run(frames_per_run)
        advance = self.synthesis_advance
        tail = self.ola[advance:] / np.where(self.env[advance:] > 1e-11, self.env[advance:], 1.0)
        y = np.concatenate([y, tail * GAIN])
        y = y[: max(0, self.n_in - self.n_out)]   # past the input there is only padding, under a near-zero window
        self._start()
        return y
