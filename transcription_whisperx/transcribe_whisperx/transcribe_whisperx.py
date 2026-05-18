from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from typing import Optional, Any, List, Dict
import torch
import os
import whisperx
import logging, traceback
from pydantic import BaseModel
from google.cloud import storage
import tempfile
# ----------------------- Logger Setup -----------------------
logging.basicConfig(
    level=logging.INFO,
    format='[whisperx model]: %(message)s'
)
logger = logging.getLogger(__name__)

# ----------------------- FastAPI App -----------------------
app = FastAPI()
storage_client = storage.Client()

# --------------- Other language models test ----------------

OTHER_LANGUAGE_ALIGN_MODELS = {
    "id": "indonesian-nlp/wav2vec2-indonesian-javanese-sundanese",
    "th": "airesearch/wav2vec2-large-xlsr-53-th",
    "jw": "indonesian-nlp/wav2vec2-indonesian-javanese-sundanese",
    "ms": "mesolitica/wav2vec2-xls-r-300m-mixed", 
    "lo": "SiangLao/xlsr-53-lao-asr",
    "km": "gagan3012/wav2vec2-xlsr-khmer",
    "yue": "ctl/wav2vec2-large-xlsr-cantonese",
}

# ======================= DATA STRUCTURES =======================
# Request body for /whisperx
class TranscriptionRequest(BaseModel):
    path: str                      # Local path to audio file
    model_name: str = "medium"     # Whisper model size: tiny, base, small, medium, large
    batch_size: int = 8            # Number of audio chunks processed per batch
    language: Optional[str] = None # Language code (e.g. "en"), if None Whisper will detect

# Response body for /whisperx
# {
#     "language": "en",                 # Detected or specified language
#     "segments": [                     # List of sentence-level transcriptions
#         {
#             "start": 1.23,           # Segment start time (in seconds)
#             "end": 4.56,             # Segment end time (in seconds)
#             "text": "Hello world."   # Transcribed sentence
#         },
#         ...
#     ]
# }

# Request body for /whisperx_align
class AlignmentRequest(BaseModel):
    path: str                        # Local path to audio file
    segments: List[Dict[str, Any]]   # Output segments from WhisperX transcription
    language: str                    # Language code (must match segments)
    batch_size: int = 8              # (Optional) not used yet, kept for future alignment batching

# Response body for /whisperx_align
# {
#     "word_ts": [                    # List of word-level timestamps
#         {
#             "text": "Hello",       # Word text
#             "start": 1.23,         # Word start time
#             "end": 1.67            # Word end time
#         },
#         ...
#     ]
# }

# ======================= API ENDPOINTS =======================
@app.post("/predict")
async def predict(request: Request):
    """
    Vertex AI style prediction endpoint for WhisperX transcription.

    Expected request format:
    {
        "instances": [
            {
                "path": "gs://bucket/audio.wav" or "/local/path/audio.wav",  # Audio file path (GCS or local)
                "model_name": "base",          # Optional: WhisperX model name
                "batch_size": 8,               # Optional: batch size for processing
                "language": "en"               # Optional: language code
            }
        ]
    }

    Returns:
    {
        "predictions": [
            {
                "word_ts": [ ... ]   # Word-level timestamps after alignment
            }
        ]
    }
    """
    try:
        payload = await request.json()
        instances = payload.get("instances", [])
        predictions = []

        for instance in instances:
            path = instance.get("path")
            model_name = instance.get("model_name") or "medium"   # DEFAULT
            batch_size = int(instance.get("batch_size", 8))
            language = instance.get("language")

            if not path:
                return JSONResponse(status_code=400, content={"error": "Missing 'path' in instance"})

            local_path = None
            is_temp = False
            try:
                # GCS or local path
                if path.startswith("gs://"):
                    local_path = download_gcs_file(path)  # may raise
                    is_temp = True
                else:
                    local_path = path
                    if not os.path.exists(local_path):
                        return JSONResponse(
                            status_code=404,
                            content={"error": f"File not found at path: {local_path}"}
                        )

                # Run WhisperX transcription
                result, detected_lang = run_whisperx_pipeline(
                    audio_path=local_path,
                    model_name=model_name,
                    batch_size=batch_size,
                    language=language,
                )
                
                final_lang = language or detected_lang
                # Align (word-level)
                word_ts = whisperx_alignment(
                    audio_path=local_path,
                    language=final_lang,
                    segments=result["segments"]
                )
                predictions.append({"word_ts": word_ts})


            finally:
                # Clean temp file if we downloaded from GCS
                if is_temp and local_path and os.path.exists(local_path):
                    try:
                        os.remove(local_path)
                    except Exception:
                        pass

        return {"predictions": predictions}


    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        logger.error(f"Error in /predict:\n{error_trace}")
        return JSONResponse(
            status_code=500,
            content={
                "error": str(e),
                "traceback": error_trace
            }
        )

@app.get("/health")
async def health_check():
    return JSONResponse(status_code=200, content={"status": "healthy"})

# ======================= HELPER FUNCTIONS =======================
def download_gcs_file(gcs_path: str) -> str:
    """Download GCS file to a temp location and return local path."""
    if not gcs_path.startswith("gs://"):
        raise ValueError(f"Invalid GCS path: {gcs_path}")
    # Robust parse: strip "gs://", split once
    no_scheme = gcs_path[5:]  # remove "gs://"
    parts = no_scheme.split("/", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid GCS path: {gcs_path}")
    bucket_name, blob_name = parts[0], parts[1]

    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_name)

    suffix = os.path.splitext(blob_name)[1]
    fd, tmp_path = tempfile.mkstemp(suffix=suffix or ".bin")
    os.close(fd)

    blob.download_to_filename(tmp_path)
    logger.info(f"Downloaded {gcs_path} to {tmp_path}")
    return tmp_path

def run_whisperx_pipeline(audio_path: str, model_name: str, batch_size: int, language: Optional[str] = None):
    """
    Load WhisperX model and run sentence-level transcription.
    Priority:
        1. Try local model cache: /tmp/whisperx_model_<model_name>
        2. If not present → download from GCS and load
        3. Else fallback to WhisperX default (HF download)
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "float16" if device == "cuda" else "int8"

    logger.info(f"Loading WhisperX model '{model_name}' on device={device}")

    # ------------------------------
    # (1) Try local model cache
    # ------------------------------
    local_model_dir = f"/tmp/whisperx_model_{model_name}"
    if os.path.exists(local_model_dir):
        try:
            model = whisperx.load_model(
                model_name,
                device=device,
                compute_type=dtype,
                language=language,
                model_dir=local_model_dir
            )
            logger.info(f"Loaded WhisperX model from local cache: {local_model_dir}")
        except Exception as e:
            logger.warning(f"Failed to load local model: {e}, fallback to GCS...")
            model = None
    else:
        model = None

    # ------------------------------
    # (2) If local load failed → try GCS
    # ------------------------------
    if model is None:
        try:
            gcs_model_dir = download_whisper_model_dir(model_name)
            logger.info(f"Downloaded WhisperX model to: {gcs_model_dir}")

            model = whisperx.load_model(
                model_name,
                device=device,
                compute_type=dtype,
                language=language,
                model_dir=gcs_model_dir
            )
            logger.info(f"Loaded WhisperX model from GCS directory: {gcs_model_dir}")
        except Exception as e:
            logger.warning(f"GCS download failed: {e}, fallback to public HF model...")
            model = None

    # ------------------------------
    # (3) Final fallback → default HF download
    # ------------------------------
    if model is None:
        model = whisperx.load_model(model_name, device=device, compute_type=dtype, language=language)
        logger.info("Loaded WhisperX model from HuggingFace (default)")

    # ------------------------------
    # Transcribe
    # ------------------------------
    result = model.transcribe(audio_path, batch_size=batch_size)
    language = result["language"]

    del model
    torch.cuda.empty_cache()

    return result, language

def download_whisper_model_dir(model_name: str) -> str:
    """
    Download WhisperX acoustic model from GCS bucket.
    Example structure:
        gs://cosmos-tsd-models/whisperx/base/model/
        gs://cosmos-tsd-models/whisperx/base/processor/
    """
    bucket_name = "cosmos-tsd-models"
    prefix = f"whisperx/{model_name}/"

    local_dir = f"/tmp/whisperx_model_{model_name}"
    if os.path.exists(local_dir):
        return local_dir  # Already cached

    os.makedirs(local_dir, exist_ok=True)

    bucket = storage_client.bucket(bucket_name)
    blobs = list(bucket.list_blobs(prefix=prefix))

    if not blobs:
        raise RuntimeError(f"No WhisperX model found in gs://{bucket_name}/{prefix}")

    for blob in blobs:
        rel_name = blob.name.replace(prefix, "")
        if rel_name.endswith("/") or rel_name == "":
            continue

        local_path = os.path.join(local_dir, rel_name)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)

        blob.download_to_filename(local_path)
        logger.info(f"Downloaded Whisper model file {blob.name} → {local_path}")

    return local_dir

def whisperx_alignment(audio_path: str, language: str, segments: List[Dict[str, Any]]):
    """
    Align word-level timestamps based on sentence-level segments.
    
    Args:
        audio_path (str): Path to the original audio file
        language (str): Language code
        segments (List[Dict]): Output from WhisperX transcription (sentence level)
    
    Returns:
        List[Dict]: Each dict contains:
            - text: word string
            - start: start timestamp
            - end: end timestamp
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Determine model name for rare languages
    model_name = None
    if language not in whisperx.alignment.DEFAULT_ALIGN_MODELS_HF and \
       language not in whisperx.alignment.DEFAULT_ALIGN_MODELS_TORCH:
        model_name = OTHER_LANGUAGE_ALIGN_MODELS.get(language)

    # -----------------------------------------
    # 1) Check for local model directory first
    # -----------------------------------------
    local_dir = f"/models/whisperx/alignment/{language}"
    if os.path.exists(local_dir):
        model_dir = local_dir
        logger.info(f"[ALIGN] Using LOCAL alignment model: {model_dir}")
    else:
        # -----------------------------------------
        # 2) Local missing → download from GCS
        # -----------------------------------------
        logger.info(f"[ALIGN] Local model not found → downloading from GCS...")
        model_dir = download_alignment_model_dir(language)
        logger.info(f"[ALIGN] Downloaded model to: {model_dir}")

    # -----------------------------------------
    # Load alignment model (local or downloaded)
    # -----------------------------------------
    model_a, metadata = whisperx.load_align_model(
        language_code=language,
        device=device,
        model_name=model_name,
        model_dir=model_dir
    )

    aligned_result = whisperx.align(segments, model_a, metadata, audio_path, device)

    # -----------------------------------------
    # Build word timestamps
    # -----------------------------------------
    wrd_ts = []
    for segment in aligned_result["segments"]:
        seg_words = segment.get("words", [])
        for i, word in enumerate(seg_words):
            text = word.get("word", "").strip()
            prev_w = seg_words[i - 1] if i > 0 else None
            next_w = seg_words[i + 1] if i + 1 < len(seg_words) else None

            start = word.get("start")
            end = word.get("end")

            # Fill missing timestamps
            if start is None:
                if prev_w and "end" in prev_w:
                    start = prev_w["end"]
                elif next_w and "start" in next_w:
                    start = next_w["start"]
            if end is None:
                if next_w and "start" in next_w:
                    end = next_w["start"]
                elif prev_w and "end" in prev_w:
                    end = prev_w["end"]

            wrd_ts.append({"text": text, "start": start, "end": end})

    del model_a
    torch.cuda.empty_cache()

    return wrd_ts

def download_alignment_model_dir(language: str) -> str:
    """
    Download alignment model folder from GCS to a local temp directory.
    Example remote path:
        gs://cosmos-tsd-models/whisperx/alignment/en/
    """
    import shutil
    bucket_name = "cosmos-tsd-models"
    prefix = f"whisperx/alignment/{language}/"

    # Local cache dir
    local_dir = f"/tmp/whisperx_align_{language}"
    if os.path.exists(local_dir):
        return local_dir   # already cached

    os.makedirs(local_dir, exist_ok=True)

    bucket = storage_client.bucket(bucket_name)
    blobs = list(bucket.list_blobs(prefix=prefix))

    if not blobs:
        raise RuntimeError(f"No alignment model found in gs://{bucket_name}/{prefix}")

    for blob in blobs:
        rel_path = blob.name.replace(prefix, "")
        if not rel_path or rel_path.endswith("/"):
            continue  # skip folders

        local_path = os.path.join(local_dir, rel_path)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)

        blob.download_to_filename(local_path)
        logger.info(f"Downloaded alignment model: {blob.name} → {local_path}")

    return local_dir