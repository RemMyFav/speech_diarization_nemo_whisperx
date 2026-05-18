


import os
import torch
import torchaudio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import logging
from nemo.collections.asr.models.msdd_models import NeuralDiarizer

import glob
from google.cloud import storage

from diarize_nemo.helpers import (
    create_config,
)

from pydantic import BaseModel

# ----------------------- Logger Setup -----------------------
logging.basicConfig(
    level=logging.INFO,
    format='[nemo diarizer]: %(message)s'
)
logger = logging.getLogger(__name__)


# ----------------------- GCP access -----------------------
_storage_client = None

# lazy initialization for storage client
def get_storage_client():
    global _storage_client
    if _storage_client is None:
        logger.info("Loading storage client")
        _storage_client = storage.Client()
    return _storage_client

# ----------------------- FastAPI App -----------------------

app = FastAPI()

class TranscriptionRequest(BaseModel):
    path: str  # Path to the audio file in shared folder


@app.post("/diarize")
async def run_diarization(request: TranscriptionRequest):
    if not os.path.exists(request.path):
        logger.error(f"Error in diarization: File not found at path: {request.path}")
        return JSONResponse(
            status_code=404,
            content={"error": f"File not found at path: {request.path}"}
        )
    try:
        result = nemo_diarization(request.path)
        logger.info(f"Diarization completed")
        return JSONResponse(
            status_code=200,
            content={"segments": result}
        )
    except Exception as e:
        logger.error(f"Error in diarization: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


# ---- New Vertex AI endpoints, currently don't do anything as they are not called in api_gateway

# format for each instance
"""
{
    'bucket_name': name of the file bucket
    'file_path': path to the file in the bucket
}
"""


@app.post("/predict")
async def vertex_predict(request: Request):
    try:
        body = await request.json()
        instances = body.get("instances", [])

        if not instances or not isinstance(instances, list):
            return JSONResponse(status_code=400, content={"error": "No instances provided"})

        predictions = []

        storage_client = get_storage_client()

        for idx, instance in enumerate(instances):
            # bucket_name = instance.get("bucket_name")
            # file_path = instance.get("file_path")
            
            gcs_path = instance.get("path")  # e.g. gs://my-audio-bucket/audio/1111.mp3
            if not gcs_path.startswith("gs://"):
                raise ValueError("Invalid GCS path format")

            bucket_name, file_path = gcs_path[5:].split("/", 1)  # remove 'gs://' and split

            if not bucket_name or not file_path:
                return JSONResponse(status_code=400, content={"error": f"Missing bucket_name or file_path in instance {idx}"})
            
            # Determine the file extension
            valid_extensions = {".wav", ".mp3", ".flac"}
            _, ext = os.path.splitext(file_path.lower())
            if ext not in valid_extensions:
                ext = ".wav"  # default if unsupported or missing
            
            # Download the file from GCS
            bucket = storage_client.bucket(bucket_name)
            blob = bucket.blob(file_path)

            # Save each file with a unique name to avoid collisions, e.g. in /tmp, with correct extension
            local_path = f"/tmp/audio_{idx}{ext}"
            blob.download_to_filename(local_path)

            # call the existing diarization function
            segments = nemo_diarization(local_path)
            
            # delete the file after processing to save disk space
            os.remove(local_path)
            
            predictions.append({"segments": segments})

        return {"predictions": predictions}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})



@app.get("/health")
async def health_check():
    return JSONResponse(status_code=200, content={"status": "ok"})


# ---- New Vertex AI endpoints



def nemo_diarization(audio_input: str, sample_rate: int = 16000):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    logger.info(f"Diarizing audio on {device}")

    ROOT = os.getcwd()
    temp_path = os.path.join(ROOT, "temp_outputs")
    os.makedirs(temp_path, exist_ok=True)

    # === 2. Load and prepare audio ===
    audio_tensor, sr = torchaudio.load(audio_input)
    if sr != sample_rate:
        audio_tensor = torchaudio.functional.resample(audio_tensor, sr, sample_rate)
    if audio_tensor.shape[0] > 1:
        audio_tensor = torch.mean(audio_tensor, dim=0, keepdim=True)  # make mono

    audio_path = os.path.join(temp_path, "mono_file.wav")
    torchaudio.save(
        audio_path,
        audio_tensor.cpu().float(),
        sample_rate,
        channels_first=True,
    )

    # === 3. Create manifest for NeMo ===
    manifest_path = os.path.join(temp_path, "input_manifest.json")
    with open(manifest_path, "w") as f:
        f.write(f'{{"audio_filepath": "{audio_path}", "offset": 0, "duration": null, "text": "", "label": "infer", "rttm_filepath": null, "uem_filepath": null}}\n')

    # === 4. Initialize and run model ===
    cfg = create_config(temp_path)
    msdd_model = NeuralDiarizer(cfg=cfg).to(device)
    msdd_model.diarize()
    del msdd_model
    torch.cuda.empty_cache()

    # === 5. Parse RTTM output ===
    # Reading timestamps <> Speaker Labels mapping
    rttm_file = os.path.join(temp_path, "pred_rttms", "mono_file.rttm")

    speaker_ts = []
    with open(rttm_file, "r") as f:
        lines = f.readlines()
        for line in lines:
            line_list = line.split(" ")
            s = int(float(line_list[5]) * 1000)
            e = s + int(float(line_list[8]) * 1000)
            speaker_ts.append([s, e, int(line_list[11].split("_")[-1])])

    return speaker_ts
