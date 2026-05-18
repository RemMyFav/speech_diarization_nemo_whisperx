import os
import requests
import functions_framework
from google.cloud import storage
from google.cloud import aiplatform
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token
import logging
import json

# Initialize GCS client
storage_client = storage.Client()

logging.basicConfig(level=logging.INFO)

# Get Vertex AI endpoint from env var
TRANSCRIPTION_DIARIZATION_INPUT  = os.getenv("TRANSCRIPTION_DIARIZATION_INPUT")
TRANSCRIPTION_DIARIZATION_OUTPUT = os.getenv("TRANSCRIPTION_DIARIZATION_OUTPUT")
OUTPUT_PREFIX = os.getenv("OUTPUT_PREFIX")
PREDICT_URL = os.getenv("PREDICT_URL")

# Supported file extensions
SUPPORTED_EXTENSIONS = (".wav", ".mp3", ".flac")

@functions_framework.cloud_event
def trigger_api_gateway(cloud_event):
    try: 
        data = cloud_event.data
        event_type = cloud_event["type"]

        if event_type != "google.cloud.storage.object.v1.finalized":
            logging.info(f"Ignoring event type for Transcription Diarization: {event_type}")
            return "Ignored"
        
        bucket_name = data["bucket"]
        file_name = data["name"]
        logging.info(f"File uploaded to bucket: {bucket_name}, file: {file_name}")

        if not (file_name.startswith(TRANSCRIPTION_DIARIZATION_INPUT) and file_name.lower().endswith(SUPPORTED_EXTENSIONS)):
            logging.info(f"Ignoring file for Transcription Diarization: {file_name}")
            return "Ignored"
        
        basename = os.path.splitext(os.path.basename(file_name))[0]
        basename = basename.rsplit("_", 1)[0]

        process_marker = f"diarization_process/{basename}.process"
        process_blob = storage_client.bucket(bucket_name).blob(process_marker)
        
        done_marker = f"completion_flags/{basename}/transcription_diarization.complete"
        done_blob = storage_client.bucket(bucket_name).blob(done_marker)

        if process_blob.exists() or done_blob.exists():
            logging.info(f"Transcription Diarization already in progress or done for {file_name}. Skipping.")
            return "Skipped"
        
        try:
            # Try to create a process marker (atomic lock)
            process_blob.upload_from_string("Transcription Diarization Started!", if_generation_match=0)
            logging.info(f"Acquired process lock. Triggering Vertex AI for {file_name}")
        except Exception as e:
            logging.info(f"Could not acquire lock for {file_name}, another function is likely running: {e}")
            return "Skipped"
    
        try:
            # Prepare payload for Vertex AI prediction
            instances = [{
                "bucket_name": bucket_name,
                "input_prefix": file_name,
                "output_bucket": TRANSCRIPTION_DIARIZATION_OUTPUT,
                "output_prefix": OUTPUT_PREFIX
            }]
            
            payload = {"instances": instances}
            logging.info(f"Triggering Cloud Run prediction at {PREDICT_URL} for {file_name}")
            response = requests.post(PREDICT_URL, json=payload)
            response.raise_for_status()

            logging.info(f"Prediction response: {response.text}")

            # Mark completion
            done_blob.upload_from_string("Transcription Diarization Completed")
            logging.info(f"Transcription Diarization completed for {file_name}")

        except Exception as e:
            logging.error(f"Diarization Vertex AI prediction failed for {file_name}: {e}")

    except Exception as e:
        logging.error(f"Unexpected error in Segmentation Cloud Function: {e}")

    return "Success"
