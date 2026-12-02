"""Install the native Windows x64 CPU runtime used for bounded worker spinning."""
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

WHEEL = "onnxruntime-1.26.0-cp314-cp314-win_amd64.whl"
SHA256 = "7ead61450d8405167c87dd3a31d8da1d576b490a57dab1aa8b82a7da6825f5aa"
URL = "https://files.pythonhosted.org/packages/d7/65/2e11055faf015e4b07f45b513fa49b391baf2e19d92d77d73ebee13c1004/" + WHEEL


def install(destination: Path, cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    wheel = cache / WHEEL
    with TemporaryDirectory(dir=cache) as temp:
        source = wheel if wheel.is_file() else Path(temp) / WHEEL
        if source != wheel:
            with urlopen(URL, timeout=90) as response, source.open("wb") as out:
                shutil.copyfileobj(response, out)
        with source.open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != SHA256:
                raise ValueError(f"CPU runtime checksum mismatch for {source}")
        if source != wheel:
            source.replace(wheel)
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(wheel) as archive:
        for member in ("capi/onnxruntime.dll", "capi/onnxruntime_providers_shared.dll",
                       "LICENSE", "ThirdPartyNotices.txt", "Privacy.md"):
            with archive.open("onnxruntime/" + member) as src, (destination / Path(member).name).open("wb") as dst:
                shutil.copyfileobj(src, dst)
