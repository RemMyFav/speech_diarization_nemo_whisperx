#!/usr/bin/env python3
import os, json, argparse, requests
import google.auth
from google.auth.transport.requests import Request as GAuthRequest
from urllib.parse import urlparse

# -------------------- tiny helpers --------------------

def require_env(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return v

def get_token() -> str:
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    creds.refresh(GAuthRequest())
    return creds.token

def build_url(region: str, project: str, endpoint_id: str, custom_domain: str | None = None) -> str:
    base = (
        f"https://{custom_domain}/v1/projects/{project}/locations/{region}/endpoints/{endpoint_id}"
        if custom_domain else
        f"https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region}/endpoints/{endpoint_id}"
    )
    return f"{base}:predict"

def save_json(path: str, obj) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def post_json(url: str, headers: dict, payload: dict, *, timeout: int = 900) -> dict:
    print(f"[POST] {url}")
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    try:
        return r.json()
    except ValueError:
        raise RuntimeError(f"Non‑JSON response from {url}. Status={r.status_code}")

def first_prediction(body: dict):
    preds = body.get("predictions")
    if not isinstance(preds, list) or not preds:
        raise RuntimeError("Response missing non-empty 'predictions' list")
    return preds[0]

# -------------------- Vertex calls --------------------

def call_whisperx(audio_gs_or_local: str, url: str, headers: dict, outdir: str,
                  *, language, model, batch_size) -> None:
    payload = {
        "instances": [{
            "path": audio_gs_or_local,
            "language": language,     # None -> server-side auto-detect
            "model_name": model,      # tiny/base/small/medium/large
            "batch_size": batch_size
        }]
    }
    body = post_json(url, headers, payload)
    pred = first_prediction(body)

    print("[WhisperX] keys:", list(pred.keys()) if isinstance(pred, dict) else type(pred))
    if isinstance(pred, dict) and "word_ts" in pred:
        print("[WhisperX] word_ts sample:", str(pred["word_ts"][:3])[:300])

    save_json(os.path.join(outdir, "whisperx_full.json"), body)
    save_json(os.path.join(outdir, "whisperx_pred.json"), pred)

def call_nemo(audio_gs_or_local: str, url: str, headers: dict, outdir: str) -> None:
    payload = {"instances": [{"path": audio_gs_or_local}]}
    body = post_json(url, headers, payload)
    pred = first_prediction(body)

    print("[NeMo] keys:", list(pred.keys()) if isinstance(pred, dict) else type(pred))
    if isinstance(pred, dict) and "segments" in pred:
        print("[NeMo] segments sample:", str(pred["segments"][:3])[:300])

    save_json(os.path.join(outdir, "diarization_full.json"), body)
    save_json(os.path.join(outdir, "diarization_pred.json"), pred)

# -------------------- End-to-end (Gateway) --------------------

def test_end_to_end(outdir: str, *,
                    gateway_url: str,
                    access_token: str,
                    bucket_name: str,
                    input_prefix: str,
                    output_bucket: str,
                    output_prefix: str,
                    output_2_bucket: str | None,
                    language: str | None,
                    model: str,
                    batch_size: int) -> str:
    """
    Call your Cloud Run Gateway /predict with fully parameterized payload.
    Returns the *root* GCS output dir (gs://bucket/prefix/) and prints it.
    """
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "instances": [
            {
                "bucket_name": bucket_name,
                "input_prefix": input_prefix,
                "output_bucket": output_bucket,
                "output_prefix": output_prefix,
                "output_2_bucket": output_2_bucket or output_bucket,
                "language": language,
                "model_name": model,
                "batch_size": batch_size,
            }
        ]
    }

    print("[End2End] POST", gateway_url)
    r = requests.post(gateway_url, headers=headers, json=payload)  # no timeout on purpose
    print("[End2End] status:", r.status_code)
    print("[End2End] content-type:", r.headers.get("content-type"))
    print("[End2End] raw length:", len(r.content))

    os.makedirs(outdir, exist_ok=True)
    raw_path = os.path.join(outdir, "end_to_end.raw.txt")
    with open(raw_path, "wb") as f:
        f.write(r.content)
    print("[End2End] raw saved ->", raw_path)

    r.raise_for_status()

    try:
        body = r.json()
    except ValueError:
        print("[End2End] Response is not valid JSON. Check raw file and Cloud Run logs.")
        return f"gs://{output_bucket}/{output_prefix}/"

    json_path = os.path.join(outdir, "end_to_end.json")
    save_json(json_path, body)
    print("[End2End] json saved ->", json_path)

    preds = body.get("predictions")
    if not preds:
        print("[End2End] Empty/missing 'predictions'. Ensure Gateway returns {'predictions': [...]} on success.")
    else:
        p0 = preds[0]
        print("[End2End] predictions[0] keys:", list(p0.keys()) if isinstance(p0, dict) else type(p0))

    out_root = f"gs://{output_bucket}/{output_prefix}/".replace("//", "/").replace("gs:/", "gs://")
    print(f"[End2End] Output GCS directory: {out_root}")
    return out_root

# -------------------- main --------------------

def main():
    """
    1) Parse CLI args (incl. e2e params: bucket/prefix & model/lang/batch)
    2) Call WhisperX endpoint
    3) Call NeMo endpoint
    4) Call Cloud Run Gateway end-to-end and print output GCS dir
    """
    ap = argparse.ArgumentParser()
    # single-file direct calls to Vertex endpoints
    ap.add_argument("--audio", default="gs://ttsfinetuning/Diarize-nemo/haike/input/FirstPostvocals.wav",
                help="gs://bucket/path/audio.(wav|mp3|flac)")
    ap.add_argument("--outdir", default="vertex_results",
                    help="Directory to save local test results")
    ap.add_argument("--language", default="en",
                    help="Language code, e.g. en; omit for auto-detect")
    ap.add_argument("--model", default="medium",
                    help="WhisperX model size: tiny|base|small|medium|large")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="Batch size for WhisperX")

    # end-to-end (Gateway) parameters — all from CLI, not hard-coded
    ap.add_argument("--e2e-url", default="https://t-sd-test-828334168221.us-central1.run.app/predict",
                    help="Cloud Run Gateway URL, e.g. https://<service>-<proj>.<region>.run.app/predict")
    ap.add_argument("--e2e-bucket", default="ttsfinetuning",
                    help="Input bucket name for Gateway (bucket_name)")
    ap.add_argument("--e2e-input-prefix", default="Diarize-nemo/haike/input/FirstPostvocals.wav",
                    help="Input prefix or file path for Gateway (input_prefix)")
    ap.add_argument("--e2e-output-bucket", default="ttsfinetuning",
                    help="Output bucket for Gateway (output_bucket)")
    ap.add_argument("--e2e-output-prefix", default="Diarize-nemo/Output",
                    help="Output prefix for Gateway (output_prefix)")
    ap.add_argument("--e2e-output2-bucket", default=None,
                    help="Optional secondary output bucket")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Required env (Vertex config)
    PROJECT = require_env("PROJECT_ID")
    REGION  = require_env("LOCATION")
    WEP_ID  = require_env("WHISPERX_ENDPOINT_ID")
    DEP_ID  = require_env("DIARIZATION_ENDPOINT_ID")
    W_DNS   = os.getenv("DEDICATED_WHISPERX_DNS")
    D_DNS   = os.getenv("DEDICATED_NEMO_DNS")

    # Vertex auth header
    t = get_token()
    headers = {"Authorization": f"Bearer {t}", "Content-Type": "application/json"}

    # WhisperX (single audio)
    w_url = build_url(REGION, PROJECT, WEP_ID, W_DNS)
    call_whisperx(
        args.audio, w_url, headers, args.outdir,
        language=args.language, model=args.model, batch_size=args.batch_size
    )

    # NeMo (single audio)
    d_url = build_url(REGION, PROJECT, DEP_ID, D_DNS)
    call_nemo(args.audio, d_url, headers, args.outdir)

    # End-to-end via Gateway (uses the SAME language/model/batch from CLI)
    access_token = require_env("ACCESS_TOKEN")  # e.g. export ACCESS_TOKEN="$(gcloud auth print-identity-token)"
    out_root = test_end_to_end(
        args.outdir,
        gateway_url=args.e2e_url,
        access_token=access_token,
        bucket_name=args.e2e_bucket,
        input_prefix=args.e2e_input_prefix,
        output_bucket=args.e2e_output_bucket,
        output_prefix=args.e2e_output_prefix,
        output_2_bucket=args.e2e_output2_bucket,
        language=args.language,
        model=args.model,
        batch_size=args.batch_size,
    )

    print("Saved to", args.outdir)
    print("End-to-end outputs under:", out_root)

if __name__ == "__main__":
    """
    /entrypoint.sh python test.py \
      --audio gs://ttsfinetuning/Diarize-nemo/haike/input/FirstPostvocals.wav \
      --language en \
      --model medium \
      --batch-size 8 \
      --e2e-url "https://t-sd-test-828334168221.us-central1.run.app/predict" \
      --e2e-bucket ttsfinetuning \
      --e2e-input-prefix "Diarize-nemo/haike/input/FirstPostvocals.wav" \
      --e2e-output-bucket ttsfinetuning \
      --e2e-output-prefix "Diarize-nemo/Output"
      """
    main()