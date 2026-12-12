import hashlib
import io
from pathlib import Path
from urllib.error import URLError
import pytest

from voxdesk import model_store as ms


@pytest.fixture
def files(monkeypatch):
    files = {name: bytes([i + 1]) * (ms.BLOCK + i) for i, name in enumerate(ms.ASSETS)}
    monkeypatch.setattr(ms, "ASSETS", {
        name: (len(content), hashlib.sha256(content).hexdigest()) for name, content in files.items()
    })
    return files


def fake_fetch(files, requests):
    def fetch(url):
        assert url.startswith(ms.BASE)
        name = url.split("/")[-1].split("?")[0]
        requests.append(name)
        load = files[name]
        return io.BytesIO(load)
    return fetch


def test_only_selected_models_and_reopen_offline(tmp_path, files):
    requests = []
    s = ms.ModelStore(tmp_path, fetch=fake_fetch(files, requests))
    assert not s.prepare("int8")
    assert not requests and not s.root.exists()
    progress = []
    assert s.prepare("int8", online=True, progress=lambda d, t: progress.append((d, t)))
    assert requests == ["enroll.onnx", "chunk_int8.onnx"]
    assert progress[0][0] == 0
    assert progress[-1][0] == progress[-1][1]
    assert list(progress) == sorted(progress)
    assert s.ready("int8")
    assert not s.ready("int8-full")
    assert not s.ready("fp16")
    assert s.prepare("fp32", online=True)
    assert requests[-1:] == ["chunk.onnx"]
    assert s.prepare("fp16", online=True)
    assert requests[-2:] == ["enroll_fp16.onnx", "chunk_fp16.onnx"]
    assert s.prepare("int8-full", online=True)
    assert requests[-1:] == ["chunk_int8_full.onnx"]
    reused = ms.ModelStore(tmp_path, fetch=lambda _: pytest.fail("network on offline restart"))
    for precision in ms.PRECISIONS:
        assert reused.prepare(precision)
        assert reused.ready(precision)


def test_legacy_import_does_not_touch_original_profiles(tmp_path, files):
    legacy = tmp_path / "old"
    legacy.mkdir()
    for name, data in files.items():
        (legacy / name).write_bytes(data)
    state = tmp_path / "data"
    (state / "profiles").mkdir(parents=True)
    existing = state / "profiles" / "profiles.json"
    existing.write_bytes(b"saved-profile-file")
    s = ms.ModelStore(state, legacy, fetch=lambda _: pytest.fail("legacy should work offline"))
    assert s.prepare("int8")
    assert s.ready("int8")
    assert sorted(x.name for x in s.root.iterdir()) == ["chunk_int8.onnx", "enroll.onnx"]
    assert existing.read_bytes() == b"saved-profile-file"
    assert {p.name: p.read_bytes() for p in legacy.iterdir()} == files


@pytest.mark.parametrize("bad", [b"short", b"\x00" * (ms.BLOCK + 1), b"x" * (ms.BLOCK + 1000)])
def test_bad_payload_and_retry_only_missing(tmp_path, files, bad):
    requests = []
    test = ms.ModelStore(tmp_path, fetch=fake_fetch({**files, "chunk_int8.onnx": bad}, requests))
    with pytest.raises(ValueError):
        test.prepare("int8", online=True)
    assert not test.ready("int8")
    assert sorted(p.name for p in test.root.iterdir()) == ["enroll.onnx"]
    retry_requests = []
    retry = ms.ModelStore(tmp_path, fetch=fake_fetch(files, retry_requests))
    assert retry.prepare("int8", online=True)
    assert retry_requests == ["chunk_int8.onnx"]
    final = test.root / "chunk_int8.onnx"
    with final.open("r+b") as f:
        f.write(b"x")
    assert not retry.ready("int8")
    assert not retry.prepare("int8", online=False)


def test_cancellation_cleans_partial_file(tmp_path, files):
    import threading
    event = threading.Event()
    s = ms.ModelStore(tmp_path, fetch=fake_fetch(files, []))
    def cancel_after_bytes(done, _):
        if done > 0:
            event.set()
    with pytest.raises(ms.Cancelled):
        s.prepare("int8", online=True, cancel=event.is_set, progress=cancel_after_bytes)
    assert not list(s.root.iterdir())


def test_network_error_is_retryable_and_has_no_url(tmp_path):
    def away(_):
        raise URLError("private-request-url")
    s = ms.ModelStore(tmp_path, fetch=away)
    with pytest.raises(RuntimeError) as got:
        s.prepare("int8", online=True)
    assert "private-request-url" not in str(got.value)
    assert not s.prepare("int8")


def test_redirect_allowlist():
    for url in ("https://huggingface.co/a", "https://us.aws.cdn.hf.co/key?q=signed"):
        assert ms._url_allowed(url)
    for url in ("http://huggingface.co/", "https://evil-cdn.hf.co/", "https://huggingface.co.test/",
                "https://user@huggingface.co/", "https://huggingface.co:8080/", "file:///tmp/a"):
        assert not ms._url_allowed(url)


@pytest.mark.parametrize("variant", ["standard", "low_latency"])
def test_optional_noise_download_is_explicit_atomic_and_offline(tmp_path, monkeypatch, variant):
    name = ms.DF_FILES[variant]
    blob = b"verified weights"
    monkeypatch.setattr(ms.DeepFilterStore, "assets", {name: (len(blob), hashlib.sha256(blob).hexdigest())})
    urls = []
    def fetch(url):
        urls.append(url)
        return io.BytesIO(blob)
    s = ms.DeepFilterStore(tmp_path, fetch=fetch)
    assert not s.prepare(variant) and not s.installed(variant) and not urls
    with pytest.raises(ms.Cancelled):
        s.prepare(variant, online=True, cancel=lambda: True)
    assert not urls and not s.root.exists()
    assert s.prepare(variant, online=True) and s.weights(variant) == blob
    assert urls == [ms.DF_BASE + name] and list(s.root.iterdir()) == [s.root / name]
    offline = ms.DeepFilterStore(tmp_path, fetch=lambda _: pytest.fail("unexpected download"))
    assert offline.installed(variant) and offline.prepare(variant, online=True)
    (s.root / name).write_bytes(b"x" * len(blob))
    assert not offline.installed(variant)
    with pytest.raises(RuntimeError, match="DeepFilterNet3"):
        offline.weights(variant)
    assert s.prepare(variant, online=True) and s.weights(variant) == blob


def test_content_is_rechecked_after_coarse_timestamp_settles(tmp_path, files, monkeypatch):
    store = ms.ModelStore(tmp_path, fetch=fake_fetch(files, []))
    monkeypatch.setattr(store, "_cacheable", lambda stamp: False)
    assert store.prepare("int8", online=True)
    path = store.root / "chunk_int8.onnx"
    same_tick = store._stamp(path)
    stat = store._stamp
    monkeypatch.setattr(store, "_stamp", lambda p: same_tick if p == path else stat(p))
    assert store.ready("int8")
    with path.open("r+b") as f:
        f.write(b"x")
    monkeypatch.setattr(store, "_cacheable", lambda stamp: True)
    assert not store.ready("int8")
    assert not store.prepare("int8")


def test_native_auth_is_origin_only(monkeypatch):
    from voxdesk import native48 as n
    from types import SimpleNamespace
    sent = []
    def capture(req, timeout):
        sent.append(req)
    monkeypatch.setattr(n, "build_opener", lambda *_: SimpleNamespace(open=capture))
    token = "hf_" + "unit" + "test"
    n._download(n.BASE + "enroll48.onnx?download=true", token)
    req = sent[0]
    assert req.get_header("Authorization") == "Bearer " + token
    assert token not in req.full_url and "Authorization" not in req.headers
    for url in ["https://cas-bridge.xethub.hf.co/fake", "https://huggingface.co/signed"]:
        redirect = ms._Redirects().redirect_request(req, None, 302, "", {}, url)
        assert not redirect.has_header("Authorization")
    with pytest.raises(ValueError):
        n._download("https://example.com/not-allowed", token)
    assert len(sent) == 1


def test_native_download_integrity_and_repair(monkeypatch, tmp_path):
    from voxdesk import native48 as n
    items = {key: key.encode() for key in n.ASSETS}
    for k, data in items.items():
        monkeypatch.setitem(n.ASSETS, k, (len(data), hashlib.sha256(data).hexdigest()))
    seen = []
    def fetch(url):
        seen.append(url)
        key = url.split("/")[-1].split("?")[0]
        return io.BytesIO(items[key])
    st = n.Native48Store(tmp_path, fetch=fetch)
    assert not st.prepare("native48") and not seen
    assert st.prepare("native48", online=True)
    assert st.ready("native48") and len(seen) == 2
    assert all(n.REVISION in url and url.startswith(n.BASE) for url in seen)
    assert st.prepare("native48") and len(seen) == 2
    f = st.root / "enroll48.onnx"
    f.write_bytes(b"bad")
    st._fetch = lambda _: io.BytesIO(b"incomplete")
    with pytest.raises(ValueError):
        st.prepare("native48", online=True)
    assert f.read_bytes() == b"bad" and not list(st.root.glob("*.part"))
    st._fetch = fetch
    assert st.prepare("native48", online=True) and len(seen) == 3
    assert n.files(tmp_path) == tuple(str(st.root / k) for k in items)
