# testing transcription_whisperx
import os
import sys
import importlib.util
from fastapi.testclient import TestClient

repo_root = os.path.dirname(os.path.dirname(__file__))
pkg_dir = os.path.join(repo_root, "transcribe_whisperx")

# Create package container
import types
transcribe_whisperx_pkg = types.ModuleType("transcribe_whisperx")
transcribe_whisperx_pkg.__path__ = [pkg_dir]
sys.modules["transcribe_whisperx"] = transcribe_whisperx_pkg

# Step 2: Load main
main_path = os.path.join(pkg_dir, "transcribe_whisperx.py")
spec = importlib.util.spec_from_file_location("transcribe_whisperx.transcribe_whisperx", main_path)
main = importlib.util.module_from_spec(spec)
sys.modules["transcribe_whisperx.transcribe_whisperx"] = main
spec.loader.exec_module(main)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
module_path = os.path.join(REPO_ROOT, "transcribe_whisperx.py")

def test_transcribe_whisperx_health():
    assert hasattr(main, "app"), "transcribe_whisperx must expose 'app'"
    client = TestClient(main.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "healthy"}
