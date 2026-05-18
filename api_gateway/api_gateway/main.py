
import requests
import os
import glob
import re
import tempfile
import logging
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, Form
from fastapi import Request as F_Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ValidationError
from google.cloud import storage
import requests

import google.auth
from google.auth.transport.requests import Request


from api_gateway.helpers import (
    process_language_arg,
    get_sentences_speaker_mapping,
    get_words_speaker_mapping,
    get_realigned_ws_mapping_with_punctuation,
    get_speaker_aware_transcript,
    write_srt,
)


# ----------------------- Logger Setup -----------------------
logging.basicConfig(
    level=logging.INFO,
    format='[api_gateway]: %(message)s'
)
logger = logging.getLogger(__name__)

# ----------------------- FastAPI App -----------------------


app = FastAPI()

# ----------------------- Google storage client setup -----------------------
_storage_client = None

# lazy initialization for storage client
def get_storage_client():
    global _storage_client
    if _storage_client is None:
        logger.info("Loading storage client")
        _storage_client = storage.Client()
    return _storage_client

# also auth and token etc, things needed to send vertex ai transcription requests


# ----------------------------------------------

# ==== VERTEX AI ENDPOINTS ====

# # these 2 env variables are being made invalid as whisperx and nemo containers are adjusting to take the audio file from the input folder directly
# GCS_SHARED_BUCKET = os.getenv("GCS_SHARED_BUCKET")
# GCS_SHARED_BUCKET_PATH = os.getenv("GCS_SHARED_BUCKET_PATH")

PROJECT_ID = os.getenv("PROJECT_ID")
LOCATION = os.getenv("LOCATION")

WHISPERX_ENDPOINT_ID = os.getenv("WHISPERX_ENDPOINT_ID")

TRANSCRIPTION_ENDPOINT_ID = os.getenv("TRANSCRIPTION_ENDPOINT_ID", WHISPERX_ENDPOINT_ID)
ALIGNMENT_ENDPOINT_ID = os.getenv("ALIGNMENT_ENDPOINT_ID", WHISPERX_ENDPOINT_ID)

DIARIZATION_ENDPOINT_ID = os.getenv("DIARIZATION_ENDPOINT_ID")

DEDICATED_WHISPERX_DNS = os.getenv("DEDICATED_WHISPERX_DNS", None)
DEDICATED_NEMO_DNS = os.getenv("DEDICATED_NEMO_DNS", None)

# ==== prefix and suffix filtering ====

INPUT_PREFIXES_RAW = os.getenv("INPUT_PREFIXES", "") or os.getenv("INPUT_PREFIX", "")
# semicolon-separated list of allowed prefixes (e.g. "uploads/audio/;staging/")
ALLOWED_PREFIXES = [p.strip() for p in INPUT_PREFIXES_RAW.split(";") if p.strip()]

# semicolon-separated list of allowed suffixes or object names (e.g. ".wav;.mp3,final.wav")
# each entry is matched either as an endswith() or exact basename equality.
INPUT_SUFFIXES_RAW = os.getenv("INPUT_SUFFIXES", "") or os.getenv("INPUT_SUFFIX", "")
ALLOWED_SUFFIXES = [s.strip().lower() for s in INPUT_SUFFIXES_RAW.split(";") if s.strip()]

# If neither env var is set, behavior is unchanged (no prefix/suffix restriction).


BASE_WHISPERX_CONFIG = {
    "model_name": "medium",
    "batch_size": 8
}
# ---- request schemas ----
class TranscriptionRequest(BaseModel):
    bucket_name: str
    input_prefix: str
    output_bucket: str
    output_prefix: str
    whisperx_align: str = "true"
    stemming: bool = True
    suppress_numerals: bool = False
    model_name: str = "medium"
    batch_size: int = 8
    language: Optional[str] = None
    # toggle to allow disabling immediate pre-aligned transcript write
    write_pre_aligned: bool = True


class PredictRequest(BaseModel):
    instances: List[TranscriptionRequest]


@app.post("/predict")
async def vertex_predict(request: F_Request):
    try:
        body = await request.json()

        # Validate incoming request body → must be {"instances": [ ... ]}
        try:
            predict_req = PredictRequest.parse_obj(body)
        except ValidationError as ve:
            return JSONResponse(status_code=400, content={"error": "Invalid request format", "details": ve.errors()})

        predictions = []

        # lazy initialization of storage client
        storage_client = get_storage_client()

        # process each validated instance (as Pydantic model)
        for idx, instance in enumerate(predict_req.instances):
            # instance is a TranscriptionRequest
            language = process_language_arg(instance.language, instance.model_name)
            logger.info(f"user input language: {language}")
            if language is None:
                logger.info(f"No language specified, using first detected language for transcription")

            # Access buckets (these are google.cloud.storage.Bucket objects)
            input_bucket = storage_client.bucket(instance.bucket_name)
            output_bucket = storage_client.bucket(instance.output_bucket)
            # output_2_bucket = storage_client.bucket(instance.output_2_bucket) # dropped from requirement due to no longer needing a second bucket

            # List audio files in the input bucket with the specified prefix
            blobs = list(input_bucket.list_blobs(prefix=instance.input_prefix))
            audio_extensions = ('.wav', '.mp3', '.flac')
            audio_blobs = [blob for blob in blobs if blob.name.lower().endswith(audio_extensions)]

            for audio_blob in audio_blobs:
                # Get the audio file basename
                audio_filename = os.path.basename(audio_blob.name)
                audio_basename = os.path.splitext(audio_filename)[0]

                
                # === deprecating as buffer bucket folder path is being removed ===
#                 # Build destination blob path in shared bucket
#                 dest_blob_name = f"{GCS_SHARED_BUCKET_PATH}/{audio_filename}"
#                 source_bucket = audio_blob.bucket
#                 destination_bucket = storage_client.bucket(GCS_SHARED_BUCKET)

#                 # Copy blob directly within GCS
#                 source_bucket.copy_blob(
#                     audio_blob,
#                     destination_bucket,
#                     new_name=dest_blob_name
#                 )
#                 logger.info(f"Copied {audio_blob.name} to gs://{GCS_SHARED_BUCKET}/{dest_blob_name}")

#                 # Build shared GCS path for downstream services
#                 shared_gcs_path = f"gs://{GCS_SHARED_BUCKET}/{dest_blob_name}"
                # === deprecating as buffer bucket folder path is being removed ===
    
                # adjusted to use the input folder path directly without copying
                shared_gcs_path = f"gs://{instance.bucket_name}/{audio_blob.name.lstrip('/')}"
            
                logger.info(f"processing file at {shared_gcs_path}")

                # Prepare whisperx transcription request (uses Vertex AI wrapper)
                whisperx_config = BASE_WHISPERX_CONFIG.copy()
                whisperx_config["path"] = shared_gcs_path
                whisperx_config["language"] = language
                whisperx_config["model_name"] = instance.model_name
                whisperx_config["batch_size"] = instance.batch_size


                """
                Code assuming whisperx's predict endpoint do both transcription and alignment
                """
                logger.info(f"Calling WhisperX transcription and alignment")
                whisperx_result = call_whisperx_vertex_ai(whisperx_config)
        
                if "error" in whisperx_result:
                    error_message = whisperx_result.get("error", "unknown")
                    logger.error(f"WhisperX failed: {error_message}")
                    predictions.append({
                        "status": "failure",
                        "message": f"{error_message}",
                    })
                    continue
                else:
                    # assume result returns word timestamps
                    word_timestamps = whisperx_result.get("word_ts", [])
                
                
                    
#                 # debug print
#                 logger.info(f"[word timestamp]: {word_timestamps}")

                # call NeMo diarization via Vertex AI wrapper
                logger.info("Diarization with nemo")
                diarization_result = call_nemo_diarization_vertex_ai(shared_gcs_path)

                if "error" in diarization_result:
                    error_message = diarization_result.get("error", "unknown")
                    logger.error(f"Diarization failed: {error_message}")
                    predictions.append({
                        "status": "failure",
                        "message": f"{error_message}",
                    })
                    continue
                else:
                    speaker_ts = diarization_result.get("segments", [])
                    
                # # debug print
                # logger.info(f"[speaker ts]: {speaker_ts}")

                # mapping & post-processing
                logger.info("Mapping & post-processing")
                wsm = get_words_speaker_mapping(word_timestamps, speaker_ts, "start")
                wsm = get_realigned_ws_mapping_with_punctuation(wsm)
                ssm = get_sentences_speaker_mapping(wsm, speaker_ts)

                # write diarized outputs
                if ssm:
                    write_diarization_outputs(
                        ssm,
                        audio_basename,
                        output_bucket,
                        # output_2_bucket, # dropped from requirement due to no longer needing a second bucket
                        instance.output_prefix,
                    )

                predictions.append({
                    "status": "success",
                    "message": "Processing completed.",
                })

        return {"predictions": predictions}

    except Exception as e:
        logger.exception("Unhandled error in /predict")
        return JSONResponse(status_code=500, content={"error": str(e)})



@app.get("/health")
async def health_check():
    return JSONResponse(status_code=200, content={"status": "ok"})

"""
Functions for calling other deployed models in Vertex AI
"""


def get_access_token():
    """Get OAuth2 access token using Google Application Default Credentials"""
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    credentials.refresh(Request())
    return credentials.token


def get_vertex_url(region: str, project_id: str, endpoint_id: str, path: str, custom_domain: str = None) -> str:
    """
    Generate Vertex AI endpoint URL for default or dedicated endpoints.
    
    Args:
        region (str): Vertex AI region (e.g., "us-central1")
        project_id (str): GCP project ID
        endpoint_id (str): Vertex AI endpoint ID
        path (str): The method/action (e.g., "predict", "explain")
        custom_domain (str, optional): Dedicated endpoint domain, e.g., "1234567890-uc.aiplatform.googleapis.com"
                                       If provided, this will override the default regional domain.
    
    Returns:
        str: Full URL for the Vertex AI endpoint request.
    """
    if custom_domain:
        base_url = f"https://{custom_domain}/v1/projects/{project_id}/locations/{region}/endpoints/{endpoint_id}"
    else:
        base_url = f"https://{region}-aiplatform.googleapis.com/v1/projects/{project_id}/locations/{region}/endpoints/{endpoint_id}"
    
    return f"{base_url}:{path}"




# -- Transcription + Alignment, assuming the WhisperX's predict endpoint does both --
def call_whisperx_vertex_ai(whisperx_config: dict):
    """
    Call the deployed Vertex AI model for WhisperX transcription and alignment.

    :param whisperx_config: dict matching whisperx_config expected input format.
    :return: JSON response from Vertex AI predict API or error dict.
    """
    try:
        token = get_access_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        payload = {
            "instances": [whisperx_config]
        }

        transcription_url = get_vertex_url(LOCATION, PROJECT_ID, WHISPERX_ENDPOINT_ID, "predict", DEDICATED_WHISPERX_DNS)
        response = requests.post(transcription_url, json=payload, headers=headers)
        response.raise_for_status()
        response_json = response.json()
        
        if "predictions" in response_json:
            # currently only take in first of the list, which assumes only one instances being passed
            return response_json["predictions"][0] 
        else:
            return response.json()

    except requests.exceptions.HTTPError as e:
        print(f"[WhisperX Vertex AI Error] HTTP {e.response.status_code}: {e.response.text}")
        return {"error": f"HTTP {e.response.status_code}", "detail": e.response.text}

    except Exception as e:
        print(f"[WhisperX Vertex AI Error] Unexpected error: {str(e)}")
        return {"error": "Unexpected error", "detail": str(e)}
    
    
    return

# -- NeMo diarization --
def call_nemo_diarization_vertex_ai(audio_path: str):
    """
    Call the deployed Vertex AI model for diarization.
    
    :param audio_path: GCS path to the audio file, e.g. "gs://bucket-name/path/to/audio.mp3"
    :return: JSON response from Vertex AI predict API or error dict
    """
    try:
        token = get_access_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        
        payload = {
            "instances": [
                {"path": audio_path}
            ]
        }
        diarization_url = get_vertex_url(LOCATION, PROJECT_ID, DIARIZATION_ENDPOINT_ID, "predict", DEDICATED_NEMO_DNS)
        response = requests.post(diarization_url, json=payload, headers=headers)
        response.raise_for_status()
        response_json = response.json()
        
        if "predictions" in response_json:
            return response_json["predictions"][0]
        else:
            return response.json()
    
    except requests.exceptions.HTTPError as e:
        print(f"[Diarization Vertex AI Error] HTTP error: {e.response.status_code} - {e.response.text}")
        return {"error": f"Diarization HTTP error {e.response.status_code}", "detail": e.response.text}
    
    except requests.exceptions.RequestException as e:
        print(f"[Diarization Vertex AI Error] Request failed: {str(e)}")
        return {"error": "Diarization request failed", "detail": str(e)}
    
    except Exception as e:
        print(f"[Diarization Vertex AI Error] Unexpected error: {str(e)}")
        return {"error": "Unexpected error during diarization call", "detail": str(e)}

    

"""
Show outputs
"""

# def write_diarization_outputs(
#     ssm,
#     audio_basename,
#     output_bucket,
#     output_2_bucket,
#     output_prefix,
# ):
#     """
#     Write diarized outputs in various formats to cloud buckets.

#     Args:
#         ssm (List[Dict]): Speaker segmented metadata.
#         audio_basename (str): Base filename of the audio file (without extension).
#         output_bucket: GCS bucket object for primary outputs.
#         output_2_bucket: GCS bucket object for secondary output location.
#         output_prefix: 
#     """

#     # Define the output folder path based on the audio filename
#     output_folder_path = os.path.join(output_prefix, audio_basename)

#     # Write first output file using speaker-aware formatting
#     txt_blob_1 = output_bucket.blob(f"{output_folder_path}/{audio_basename}1.txt")
#     with txt_blob_1.open("w") as f:
#         get_speaker_aware_transcript(ssm, f)

#     # Write second output file with direct text formatting to first bucket
#     txt_blob_2 = output_bucket.blob(f"{output_folder_path}/{audio_basename}2.txt")
#     with txt_blob_2.open("w") as text_file:
#         for item in ssm:
#             start = item['start_time'] / 1000
#             end = item['end_time'] / 1000
#             speaker_id = item['speaker']
#             speaker_number = int(speaker_id.split(' ')[1])
#             transcript = item['text']
#             text_file.write(f"[{start:.2f} - {end:.2f}] SPEAKER_{speaker_number:02}: {transcript}\n")

#     # Write same second file to alternate output bucket
#     txt_blob_2_alt = output_2_bucket.blob(f"{audio_basename}2.txt")
#     with txt_blob_2_alt.open("w") as text_file:
#         for item in ssm:
#             start = item['start_time'] / 1000
#             end = item['end_time'] / 1000
#             speaker_id = item['speaker']
#             speaker_number = int(speaker_id.split(' ')[1])
#             transcript = item['text']
#             text_file.write(f"[{start:.2f} - {end:.2f}] SPEAKER_{speaker_number:02}: {transcript}\n")

#     # Write subtitle output
#     srt_blob = output_bucket.blob(f"{output_folder_path}/{audio_basename}.srt")
#     with srt_blob.open("w") as srt:
#         write_srt(ssm, srt)
        
        
        
"""
adjusted output writer, no longer writes to a different bucket
"""



def write_diarization_outputs(
    ssm,
    audio_basename,
    output_bucket,
    output_prefix,
):
    """
    Write diarized outputs in various formats to cloud buckets.

    Args:
        ssm (List[Dict]): Speaker segmented metadata.
        audio_basename (str): Base filename of the audio file (without extension).
        output_bucket: GCS bucket object for primary outputs.
        output_prefix: 
    """
    # Remove known vocal suffixes from the basename
    audio_basename = re.sub(r"_(vocal|vocals)$", "", audio_basename, flags=re.IGNORECASE)

    # Define the output folder path based on the audio filename
    output_folder_path = os.path.join(output_prefix, audio_basename)

    # Write first output file using speaker-aware formatting
    txt_blob_1 = output_bucket.blob(f"{output_folder_path}/{audio_basename}1.txt")
    with txt_blob_1.open("w") as f:
        get_speaker_aware_transcript(ssm, f)

    # Write second output file with direct text formatting to first bucket
    txt_blob_2 = output_bucket.blob(f"{output_folder_path}/{audio_basename}2.txt")
    with txt_blob_2.open("w") as text_file:
        for item in ssm:
            start = item['start_time'] / 1000
            end = item['end_time'] / 1000
            speaker_id = item['speaker']
            speaker_number = int(speaker_id.split(' ')[1])
            transcript = item['text']
            text_file.write(f"[{start:.2f} - {end:.2f}] SPEAKER_{speaker_number:02}: {transcript}\n")

    # Write subtitle output
    srt_blob = output_bucket.blob(f"{output_folder_path}/{audio_basename}.srt")
    with srt_blob.open("w") as srt:
        write_srt(ssm, srt)



async def process_one_audio_blob(
    input_bucket_name: str,
    object_name: str,
    output_bucket_name: str,
    # output_2_bucket_name: str, # dropped from requirement due to no longer needing a second bucket
    output_prefix: str,
    model_name: str,
    batch_size: int,
    language: Optional[str],
) -> dict:
    language = process_language_arg(language, model_name)
    logger.info(f"user input language: {language or 'auto-detect (first detected)'}")

    # lazy initialization of storage client
    storage_client = get_storage_client()

    input_bucket = storage_client.bucket(input_bucket_name)
    output_bucket = storage_client.bucket(output_bucket_name)
    # output_2_bucket = storage_client.bucket(output_2_bucket_name) # dropped from requirement due to no longer needing a second bucket

    audio_blob = input_bucket.blob(object_name)
    audio_filename = os.path.basename(object_name)
    audio_basename = os.path.splitext(audio_filename)[0]

    # === deprecating as buffer bucket folder path is being removed ===
#     dest_blob_name = f"{GCS_SHARED_BUCKET_PATH}/{audio_filename}"
#     destination_bucket = storage_client.bucket(GCS_SHARED_BUCKET)
#     audio_blob.bucket.copy_blob(audio_blob, destination_bucket, new_name=dest_blob_name)
#     logger.info(f"Copied {object_name} to gs://{GCS_SHARED_BUCKET}/{dest_blob_name}")

#     shared_gcs_path = f"gs://{GCS_SHARED_BUCKET}/{dest_blob_name}"
    # === deprecating as buffer bucket folder path is being removed ===
    
    # adjusted to use input folder path directly
    shared_gcs_path = f"gs://{input_bucket_name}/{object_name.lstrip('/')}"
    
    logger.info(f"processing file at {shared_gcs_path}")

    whisperx_config = BASE_WHISPERX_CONFIG.copy()
    whisperx_config.update({
        "path": shared_gcs_path,
        "language": language,
        "model_name": model_name,
        "batch_size": batch_size,
    })

    logger.info("Calling WhisperX transcription and alignment")
    whisperx_result = call_whisperx_vertex_ai(whisperx_config)
    if "error" in whisperx_result:
        return {"status": "failure", "step": "whisperx", "message": whisperx_result.get("detail") or whisperx_result.get("error")}

    word_timestamps = whisperx_result.get("word_ts", [])

    logger.info("Diarization with nemo")
    diarization_result = call_nemo_diarization_vertex_ai(shared_gcs_path)
    if "error" in diarization_result:
        return {"status": "failure", "step": "diarization", "message": diarization_result.get("detail") or diarization_result.get("error")}
    speaker_ts = diarization_result.get("segments", [])

    logger.info("Mapping & post-processing")
    wsm = get_words_speaker_mapping(word_timestamps, speaker_ts, "start")
    wsm = get_realigned_ws_mapping_with_punctuation(wsm)
    ssm = get_sentences_speaker_mapping(wsm, speaker_ts)

    if ssm:
        write_diarization_outputs(
            ssm,
            audio_basename,
            output_bucket,
            # output_2_bucket, # dropped from requirement due to no longer needing a second bucket
            output_prefix,
        )

    return {"status": "success", "object": object_name}

# depreciated/not used
async def upload_completion_flag(bucket_name: str, audio_name: str):
    flag_path = f"completion_flags/{audio_name}.complete.txt"
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(flag_path)
    blob.upload_from_string("")
    logger.info(f"Completion flag written to: gs://{bucket_name}/{flag_path}")
    
def completion_flag_exists(bucket_name: str, audio_basename: str) -> bool:
    """Check if a completion flag already exists for this audio file."""
    marker_name = f"completion_flags/{audio_basename}.complete.txt"

    # lazy initialization of storage client
    storage_client = get_storage_client()

    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(marker_name)
    return blob.exists()
# depreciated/not used

AUDIO_EXTS = ('.wav', '.mp3', '.flac', '.m4a', '.aac')

def is_object_allowed(object_name: str) -> bool:
    """
    Return True if object_name passes prefix/suffix filters.
    If no filters set, everything is allowed.
    """
    # Prefix filtering
    if ALLOWED_PREFIXES:
        if not any(object_name.startswith(prefix) for prefix in ALLOWED_PREFIXES):
            logger.info(f"Skip object outside allowed prefixes {ALLOWED_PREFIXES}: {object_name}")
            return False

    # Suffix / exact-name filtering
    if ALLOWED_SUFFIXES:
        obj_name_lower = object_name.lower()
        base_name = os.path.basename(object_name).lower()
        for s in ALLOWED_SUFFIXES:
            if not s:
                continue
            if obj_name_lower.endswith(s) or base_name == s:
                break
        else:
            logger.info(f"Skip object not matching allowed suffixes/names {ALLOWED_SUFFIXES}: {object_name}")
            return False

    return True

@app.post("/ce_handler")
async def ce_handler(req: F_Request):
    h = req.headers
    ce_type = h.get("ce-type")
    ce_source = h.get("ce-source")
    ce_subject = h.get("ce-subject")

    if not (ce_type and ce_source and ce_subject):
        return JSONResponse(status_code=400, content={"error": "missing CloudEvents headers"})

    m = re.search(r"buckets/([^/]+)$", ce_source)
    bucket = m.group(1) if m else None
    object_name = ce_subject.split("objects/", 1)[-1] if "objects/" in ce_subject else None
    if not (bucket and object_name):
        return JSONResponse(status_code=400, content={"error": "unable to parse bucket/object from CloudEvent"})
    
    # Use the helper filter function
    if not is_object_allowed(object_name):
        return JSONResponse(status_code=200, content={"status": "ignored", "reason": "not allowed"})
        # return Response(status_code=204)

    if not object_name.lower().endswith(AUDIO_EXTS):
        logger.info(f"Skip non-audio object: {object_name}")
        return JSONResponse(status_code=200, content={"status": "ignored", "reason": "non-audio"})
        # return Response(status_code=204)

    logger.info({"msg": "CloudEvent received", "type": ce_type, "bucket": bucket, "object": object_name})
    
    audio_filename = os.path.basename(object_name)
    audio_basename = os.path.splitext(audio_filename)[0]
    
    out_bucket = os.getenv("OUTPUT_BUCKET", bucket)
    # out2_bucket = os.getenv("OUTPUT_2_BUCKET", bucket) # dropped from requirement due to no longer needing a second bucket
    out_prefix = os.getenv("OUTPUT_PREFIX", "outputs")
    
    # # --- pre-check for completion marker ---
    # if completion_flag_exists(bucket, audio_basename):
    #     logger.info(f"Skipping already processed file: {object_name}")
    #     return JSONResponse(status_code=200, content={"status": "skipped", "reason": "already_done"})

    try:
        _ = await process_one_audio_blob(
            input_bucket_name=bucket,
            object_name=object_name,
            output_bucket_name=out_bucket,
            # output_2_bucket_name=out2_bucket, # dropped from requirement due to no longer needing a second bucket
            output_prefix=out_prefix,
            model_name=BASE_WHISPERX_CONFIG["model_name"],
            batch_size=BASE_WHISPERX_CONFIG["batch_size"],
            language=None,
        )
        # await upload_completion_flag(bucket, audio_basename)
        return JSONResponse(status_code=200, content={"status": "success", "object": object_name})
    except Exception as e:
        logger.exception("ce_handler failed")
        return JSONResponse(status_code=500, content={"error": str(e)})