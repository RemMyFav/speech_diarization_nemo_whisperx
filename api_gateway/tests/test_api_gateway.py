# testing api_gateway

# tests/test_get_vertex_url.py
import sys, os
import importlib.util


repo_root = os.path.dirname(os.path.dirname(__file__))
pkg_dir = os.path.join(repo_root, "api_gateway")

# Step 1: Create fake api_gateway package container
import types
api_gateway_pkg = types.ModuleType("api_gateway")
api_gateway_pkg.__path__ = [pkg_dir]
sys.modules["api_gateway"] = api_gateway_pkg

# Step 2: Load helpers
helpers_path = os.path.join(pkg_dir, "helpers.py")
spec_helpers = importlib.util.spec_from_file_location("api_gateway.helpers", helpers_path)
helpers_module = importlib.util.module_from_spec(spec_helpers)
sys.modules["api_gateway.helpers"] = helpers_module
spec_helpers.loader.exec_module(helpers_module)

# Step 3: Load main (which can safely import helpers now)
main_path = os.path.join(pkg_dir, "main.py")
spec = importlib.util.spec_from_file_location("api_gateway.main", main_path)
main = importlib.util.module_from_spec(spec)
sys.modules["api_gateway.main"] = main
spec.loader.exec_module(main)


get_vertex_url = main.get_vertex_url  # extract the function

def test_get_vertex_url_default():
    url = get_vertex_url(
        region="us-central1",
        project_id="my-proj",
        endpoint_id="123",
        path="predict"
    )
    assert (
        url
        == "https://us-central1-aiplatform.googleapis.com/v1/projects/my-proj/locations/us-central1/endpoints/123:predict"
    )


def test_get_vertex_url_custom_domain():
    url = get_vertex_url(
        region="us-central1",
        project_id="my-proj",
        endpoint_id="123",
        path="predict",
        custom_domain="1234567890-uc.aiplatform.googleapis.com"
    )
    assert url.startswith("https://1234567890-uc.aiplatform.googleapis.com/v1/")
    assert url.endswith(":predict")


# tests/test_write_diarization_outputs.py
import io
from unittest.mock import MagicMock

write_diarization_outputs = main.write_diarization_outputs

def test_write_diarization_outputs(monkeypatch):
    ssm = [
        {"start_time": 0, "end_time": 1000, "speaker": "Speaker 1", "text": "Hello"},
        {"start_time": 1000, "end_time": 2000, "speaker": "Speaker 2", "text": "World"},
    ]

    audio_basename = "test_vocal"
    output_prefix = "outputs"

    files_written = {}

    class NoCloseStringIO(io.StringIO):
        def close(self):
            # Don’t actually close; allow reading after `with`, as by default the production code closes after writing
            self.flush()
            pass

    def fake_open(path):
        buffer = NoCloseStringIO()
        files_written[path] = buffer
        return buffer

    def fake_blob(name):
        blob = MagicMock()
        blob.open.side_effect = lambda mode: fake_open(name)
        return blob

    mock_bucket = MagicMock()
    mock_bucket.blob.side_effect = fake_blob

    One_content = "Speaker 1: Hello\n\nSpeaker 2: World"
    SRT_content = "1\n00:00:00,000 --> 00:00:01,000\nSpeaker 1: Hello\n\n2\n00:00:01,000 --> 00:00:02,000\nSpeaker 2: World"

    monkeypatch.setattr(helpers_module, "get_speaker_aware_transcript", lambda ssm, f: f.write(One_content))
    monkeypatch.setattr(helpers_module, "write_srt", lambda ssm, f: f.write(SRT_content))

    write_diarization_outputs(
        ssm=ssm,
        audio_basename=audio_basename,
        output_bucket=mock_bucket,
        output_prefix=output_prefix,
    )

    expected_files = [
        f"{output_prefix}/test/test1.txt",
        f"{output_prefix}/test/test2.txt",
        f"{output_prefix}/test/test.srt",
    ]
    assert set(files_written.keys()) == set(expected_files)

    for path, fobj in files_written.items():
        fobj.seek(0)
        assert fobj.read() != ""

    def normalize(s):
        return "\n".join(line.rstrip() for line in s.strip().splitlines())
    
    assert normalize(files_written[f"{output_prefix}/test/test1.txt"].getvalue()) == normalize(One_content)
    assert "Speaker 1" in files_written[f"{output_prefix}/test/test.srt"].getvalue()
