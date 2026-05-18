# testing diarize_nemo
import os
import sys
import importlib.util
from fastapi.testclient import TestClient

repo_root = os.path.dirname(os.path.dirname(__file__))
pkg_dir = os.path.join(repo_root, "diarize_nemo")

# Step 1: Create fake package container
import types
diarize_nemo_pkg = types.ModuleType("diarize_nemo")
diarize_nemo_pkg.__path__ = [pkg_dir]
sys.modules["diarize_nemo"] = diarize_nemo_pkg

# Step 2: Load helpers
helpers_path = os.path.join(pkg_dir, "helpers.py")
spec_helpers = importlib.util.spec_from_file_location("diarize_nemo.helpers", helpers_path)
helpers_module = importlib.util.module_from_spec(spec_helpers)
sys.modules["diarize_nemo.helpers"] = helpers_module
spec_helpers.loader.exec_module(helpers_module)

# Step 3: Load main (which can safely import helpers now)
main_path = os.path.join(pkg_dir, "diarize_nemo.py")
spec = importlib.util.spec_from_file_location("diarize_nemo.diarize_nemo", main_path)
main = importlib.util.module_from_spec(spec)
sys.modules["diarize_nemo.diarize_nemo"] = main
spec.loader.exec_module(main)

def test_diarize_nemo_health():
    assert hasattr(main, "app"), "diarize_nemo must expose 'app'"
    client = TestClient(main.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
