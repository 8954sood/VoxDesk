"""Build-time only: explicitly fetch and SHA-256 validate pinned public model assets."""
from pathlib import Path
import hashlib, urllib.request
ROOT=Path(__file__).resolve().parents[1]
BASE="https://huggingface.co/arbazsiddiqui/voxlock/resolve/2413b292bc2c337bfc19a9802aaf3e011e68e9c4/onnx/v2/"
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    dest=ROOT/"models";dest.mkdir(exist_ok=True)
    for row in (ROOT/"licenses"/"models.sha256").read_text().splitlines():
        expected,name=row.split()
        final=dest/name; tmp=dest/(name+".part")
        if final.is_file() and sha(final)==expected:continue
        urllib.request.urlretrieve(BASE+name+"?download=true",tmp)
        if sha(tmp)!=expected:
            tmp.unlink()
            raise SystemExit("SHA mismatch: "+name)
        tmp.replace(final)
        print(name)
if __name__=="__main__":main()
