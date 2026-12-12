"""Native 48 kHz client. Only user-initiated downloads use network access."""
from pathlib import Path
from urllib.request import Request, build_opener

from .model_store import ModelStore, _Redirects
from .settings import data_dir

REPO = "babihoba/VoxDesk-VoxLock-48kHz"
REVISION = "9f514ca849e86e60a23e2f2aba69bac44aaebd03"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/onnx/"
ASSETS = {
    "enroll48.onnx": (43467203, "1c119f67cb4a629e4996c509542652e96e97a2bb183a82c7135f0a6bee01d6af"),
    "chunk48_int8_1.onnx": (55317550, "eea6eff69b9fb0df4c186f183393c73b5535075548370c3c6758429f1b27491a"),
}


VARIANT_REVISION = "f108833cedfa67116bac45dcaf7b968f09790ce1"
VARIANT_BASE = f"https://huggingface.co/{REPO}/resolve/{VARIANT_REVISION}/onnx/"
VARIANTS = {
    "chunk48_int8_full.onnx": (19721892, "8af1dc42415ce66eb79bda6163386fd7a28f9e66858fe94066ae45f017e9ffdb"),
    "chunk48_fp16.onnx": (38511638, "f92759e20ebd1a514e51cebdacc9de9f08a3b3dc0dbc63812e1d44eedc94d34c"),
    "chunk48_1.onnx": (76485554, "c9d903b4b45d459ed93a5e797e6311953b5594d551933c667f985b6d8ada5864"),
}
CHUNKS = {"int8": "chunk48_int8_1.onnx", "int8-full": "chunk48_int8_full.onnx",
          "fp16": "chunk48_fp16.onnx", "fp32": "chunk48_1.onnx"}


def key(value):
    if value not in CHUNKS:
        raise ValueError("Invalid native precision")
    return "native48" if value == "int8" else "native48-" + value


KEYS = {key(v): v for v in CHUNKS}


def is_key(value):
    return value in KEYS


def precision(value):
    return KEYS[value]


def asset_url(name):
    return (VARIANT_BASE if name in VARIANTS else BASE) + name + "?download=true"


def _download(url, token):
    if url not in {asset_url(name) for name in (*ASSETS, *VARIANTS)}:
        raise ValueError("48 kHz 모델 다운로드 주소가 잘못됐어요.")
    req = Request(url, headers={"User-Agent": "VoxDesk-model-download/1", "Accept-Encoding": "identity"})
    if token:
        if not token.isascii() or not token.startswith("hf_") or not token[3:].isalnum():
            raise ValueError("Hugging Face 읽기 토큰을 확인하세요.")
        # Signed CDN URLs must never receive the user's Hub credential.
        req.add_unredirected_header("Authorization", "Bearer " + token)
    return build_opener(_Redirects()).open(req, timeout=20)


class Native48Store(ModelStore):
    @property
    def assets(self):
        return {**ASSETS, **VARIANTS}

    def __init__(self, root, *, token=None, fetch=None):
        super().__init__(root, fetch=fetch or (lambda url: _download(url, token)))
        self.root = Path(root) / "models" / REVISION

    @staticmethod
    def names(precision="native48"):
        if not is_key(precision):
            raise ValueError("Unknown 48 kHz model")
        return "enroll48.onnx", CHUNKS[KEYS[precision]]

    def url(self, name):
        return asset_url(name)


def files(root=None, precision="int8"):
    store = Native48Store(root if root is not None else data_dir())
    if not store.prepare(key(precision)):
        raise ValueError("설정 → 음성 처리에서 48 kHz 모델을 다운로드하거나 복구하세요.")
    return tuple(str(store.root / name) for name in store.names(key(precision)))


def ready():
    return Native48Store(data_dir()).prepare("native48")
