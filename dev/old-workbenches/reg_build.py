"""The registration files of an engine, built by its own install.entries(), written only below OUT.
Call: python reg_build.py ENGINE OUT  (ENGINE: a kimodo folder).
Needs: a Python that can import the engine's install.py."""
import json, sys
from pathlib import Path
from unittest.mock import patch
if len(sys.argv) != 3:
    raise SystemExit(__doc__)
engine, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
sys.path.insert(0, str(engine))
import install
out.mkdir(parents=True, exist_ok=True)
models = ["Kimodo-SOMA-RP-v1.2", "Kimodo-G1-RP-v1", "Kimodo-SMPLX-RP-v1", "TMR-SOMA-RP-v1"]
with patch.object(install, "MODELS", models), patch.object(install, "ready_models", return_value=models, create=True):
    for path, item in install.entries():
        text = json.dumps(item, ensure_ascii=False, indent=2)          # as register() writes it
        (out/path.name).write_text(text, "utf8", newline="\n")
        print(path.name, len(text.encode()), "bytes", sorted(item))
