"""Download the optional voiceprint model at build time (Docker). Never fails the build:
without the model the second_voice detector simply stays pitch-only."""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34/resolve/main/voxceleb_resnet34.onnx"
SHA256 = "9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1"

dest = Path(sys.argv[1] if len(sys.argv) > 1 else "data/models/voxceleb_resnet34.onnx")
dest.parent.mkdir(parents=True, exist_ok=True)
try:
    data = urllib.request.urlopen(URL, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("checksum mismatch")
    dest.write_bytes(data)
    print(f"voiceprint model: {dest} ({len(data) / 1e6:.1f} MB)")
except Exception as e:  # offline build, moved file: carry on without it
    print(f"voiceprint model not fetched ({e}); second_voice stays pitch-only")
