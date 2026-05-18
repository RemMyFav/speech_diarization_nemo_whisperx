# Documentation for the transcription-speaker diarization pipeline

TODO: added evaluate.py here for t-sd pipeline evaluation

# Deployment to Vertex AI:  
Below are the steps to follow for deployment of the entire pipeline to Vertex AI.

---

## Deploying WhisperX and NeMo as Vertex AI endpoints

### 1. Build and push Docker images to Artifact Registry

```bash
docker build -t us-central1-docker.pkg.dev/<PROJECT_NAME>/<REPO_NAME>/<WHISPERX IMAGE NAME>:latest ./transcription_whisperx
docker push us-central1-docker.pkg.dev/<PROJECT_NAME>/<REPO_NAME>/<WHISPERX IMAGE NAME>:latest

docker build -t us-central1-docker.pkg.dev/<PROJECT_NAME>/<REPO_NAME>/<NEMO IMAGE NAME>:latest ./diarization_nemo
docker push us-central1-docker.pkg.dev/<PROJECT_NAME>/<REPO_NAME>/<NEMO IMAGE NAME>:latest
```
Alternatively, build the images and tag them afterward also works

### 2. Upload models to Vertex AI
```bash
gcloud ai models upload \
  --region=us-central1 \
  --display-name=<whisperx model name for show> \
  --container-image-uri=us-central1-docker.pkg.dev/<PROJECT_NAME>/<REPO_NAME>/<WHISPERX IMAGE NAME>:latest
  --container-ports=8000 \
  --container-predict-route=/predict \
  --container-health-route=/health


gcloud ai models upload \
  --region=us-central1 \
  --display-name=<nemo model name for show> \
  --container-image-uri=us-central1-docker.pkg.dev/<PROJECT_NAME>/<REPO_NAME>/<NEMO IMAGE NAME>:latest
  --container-ports=8000 \
  --container-predict-route=/predict \
  --container-health-route=/health

```
Alternatively, use 8080 for container ports to follow Vertex AI convention

### 3. Create endpoints

### This is for shared endpoints, which by default have fixed 60 sec timeout, often much shorter than needed.
### Skip to sections below on dedicated endpoints for customizable timeout.
```bash
gcloud ai endpoints create --region=us-central1 --display-name=<end point name for whisperx>
gcloud ai endpoints create --region=us-central1 --display-name=<end point name for nemo>
```


### 4. Deploy models to endpoints

```bash
gcloud ai endpoints deploy-model <WHISPERX_ENDPOINT_ID> \
  --region=us-central1 \
  --model=<WHISPERX_MODEL_ID> \
  --machine-type=n1-standard-4 \
  --accelerator=type=nvidia-tesla-t4,count=1 \
  --traffic-split=0=100 \
  --service-account=828334168221-compute@developer.gserviceaccount.com


gcloud ai endpoints deploy-model <NEMO_ENDPOINT_ID> \
  --region=us-central1 \
  --model=<NEMO_MODEL_ID> \
  --machine-type=n1-standard-4 \
  --accelerator=type=nvidia-tesla-t4,count=1 \
  --traffic-split=0=100 \
  --service-account=828334168221-compute@developer.gserviceaccount.com

```

---

## Dedicated Vertex AI endpoints and domain names  
Accessing dedicated Vertex AI endpoints (needed for longer timeouts) requires using dedicated endpoint domains.

### 1. Create a dedicated endpoint via WebUI
To create a dedicated endpoint on GCP's WebUI (provided a model is ready for deployment), follow the instructment below

1: Go to Endpoint section of Vertex AI, set Region to the needed region (usually "us-central1") and click "Create".
2: In "Define your endpoint", put in a name for the endpoint (any reasonable ones), set Access to Standard, and checkmark "Enable Dedicated DNS". Press Continue.
3: In "Model settings", select the Model Name of the model you want to use (previously set when deploying them), set Version (usually the default one), and set Traffic split to 100.
4: There will be a new section below, for Advanced scaling, set Machine type to Standard n1-standard-4. Set Accelerator Type to NVIDIA Tesla T4, Accelerator count to 1.
5: Set service account to 828334168221-compute@developer.gserviceaccount.com, keep everything else the same. Click continue
6: Do not enable Model monitoring for testing purposes for now
7: Click create, it will take a while for the model to start up.

### 2. Retrieve dedicated endpoint domain name
endpoint id is available in the WebUI in the ID column
```bash
gcloud ai endpoints describe <DEDICATED_ENDPOINT_ID> --region=us-central1
```
The dedicated endpoint dns is available from "dedicatedEndpointDns:"


Example of a dedicated domain:
```bash
3554821148157935616.us-central1-828334168221.prediction.vertexai.goog
```

### 3. Use the dedicated endpoint domain for requests

The complete URL for the dedicated endpoint will look like:

```
https://<DEDICATED_ENDPOINT_DOMAIN>/v1/projects/<PROJECT_ID>/locations/us-central1/endpoints/<DEDICATED_ENDPOINT_ID>:predict
```

Replace `<DEDICATED_ENDPOINT_DOMAIN>`, `<PROJECT_ID>`, and `<DEDICATED_ENDPOINT_ID>` accordingly in your API calls to Vertex AI endpoints

us-central1 is the region id, if the region is different, change it as well


---

## Deploying api_gateway as a CloudRun function


### 1. Build and push Docker image

```bash
docker build -t us-central1-docker.pkg.dev/<PROJECT_NAME>/<REPO_NAME>/api_gateway:latest ./api_gateway
docker push us-central1-docker.pkg.dev/<PROJECT_NAME>/<REPO_NAME>/api_gateway:latest
```

### 2. Deploy to Cloud Run

```bash
gcloud run deploy t_sd_pipeline \
  --image=us-central1-docker.pkg.dev/<PROJECT_NAME>/<REPO_NAME>/api_gateway:latest \
  --platform=managed \
  --region=us-central1 \
  --allow-unauthenticated \
  --service-account=828334168221-compute@developer.gserviceaccount.com \
  --timeout=3600
```
CloudRun endpoint will be returned after the program is successfully deployed

TODO: will need to change allow-unauthenticated to something else maybe?


### 3. Adjusting env variables in Cloud Run
After the cloudrun function has been deployed, go into the YAML section of the deployed services, and add/adjust env variables before running the pipeline.
All needed env variables are shown below, by default python read env variables as strings.

```bash
env:

# # these 2 env variables are being made invalid as whisperx and nemo containers are adjusting to take the audio file from the input folder directly
# - name: GCS_SHARED_BUCKET
#   value: <the shared bucket space for passing audio files, note that this is NOT the input bucket or output bucket>
# - name: GCS_SHARED_BUCKET_PATH
#   value: <the shared space for passing audio files , note that this is NOT the input path or output path that the pipeline triggers on>

- name: PROJECT_ID
  value: <project id of the shared spaces>
- name: LOCATION
  value: <location of the shared spaces>
- name: WHISPERX_ENDPOINT_ID
  value: <endpoint id of the whisperx container>
- name: DIARIZATION_ENDPOINT_ID
  value: <endpoint id of the nemo diarization container>
- name: DEDICATED_WHISPERX_DNS
  value: <dedicated dns for whisperx, since it need dedicated space to run things>
- name: DEDICATED_NEMO_DNS
  value: <dedicated dns for nemo, since it need dedicated space to run things>
- name: OUTPUT_BUCKET
  value: <default output locations>
- name: OUTPUT_PREFIX
  value: <default output paths/folders>
- name: INPUT_PREFIXES
  value: <semi-colon separated lists of prefixes, including folder paths for the pipeline to monitor over, if left empty then it will not filter out anything>
- name: INPUT_SUFFIXES
  value: <semi-colon separated lists of suffixes for the pipeline to monitor over, if left empty then it will not filter out anything>
```
Example:

```bash
env:
# # these 2 env variables are being made invalid as whisperx and nemo containers are adjusting to take the audio file from the input folder directly
# - name: GCS_SHARED_BUCKET
#   value: ttsfinetuning
# - name: GCS_SHARED_BUCKET_PATH
#   value: Diarize-nemo/pipeline_shared

- name: PROJECT_ID
  value: core-dev-435517
- name: LOCATION
  value: us-central1
- name: WHISPERX_ENDPOINT_ID
  value: '3638137741264289792'
- name: DIARIZATION_ENDPOINT_ID
  value: '3554821148157935616'
- name: DEDICATED_WHISPERX_DNS
  value: 3638137741264289792.us-central1-828334168221.prediction.vertexai.goog
- name: DEDICATED_NEMO_DNS
  value: 3554821148157935616.us-central1-828334168221.prediction.vertexai.goog
- name: OUTPUT_BUCKET
  value: cosmos_testing
- name: OUTPUT_PREFIX
  value: outputs
- name: INPUT_PREFIXES
  value: inputs/;in/
- name: INPUT_SUFFIXES
  value: 
```

### 4. Request example:
```bash
curl -X POST "https://t-sd-test-828334168221.us-central1.run.app/predict" \
  -H "Authorization: Bearer <ACCESS_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [
      {
        "bucket_name": "ttsfinetuning",
        "input_prefix": "Diarize-nemo/Input/test_audio.mp3",
        "output_bucket": "ttsfinetuning",
        "output_prefix": "Diarize-nemo/Output",
        "output_2_bucket": "ttsfinetuning"
      }
    ]
  }'
```



# Pipeline internal interface:

To keep the interface consistent, each container is run as a uvicorn server and accessible via HTTP requests.
All requests are received by creating a class extending from the BaseModel class from pydantic.
For sending requests, follow the pattern to create a dictionary containing the needed information and send it as the json part of an HTTP request

```python
response = requests.post(URL, json={"path": audio_path})
```

## internal interface: Vertex AI deployment
for passing request when everything is deployed as Vertex AI endpoints, everything must follow Vertex AI standard.
As such all json content are instead wrapped in a list and put in a dict, pointed to by a key "instances".
Example:

```python
token = get_access_token()
headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/json",
}

payload = {
    "instances": [whisperx_config]
}
```


These are the current input output formats, they can be changed
## whisperx transcription and alignment
WhisperX transcription and alignment is combined into one endpoint for deployment purposes
Input:
```python
{
    "path": # path to the audio file in shared folder, including the shared folder name
    "model_name": "medium",# model name, usually "medium"
    "batch_size": 8,# batch size
    "language": None,# language of the input, optional
}

```

Output:
```python
{
    "word_ts": , # word level timestamps
}

```

## transcription
(currently non-functional)
Input:

```python
{
    "path": # path to the audio file in shared folder, including the shared folder name
    "whisperx_align": "false" # enable or disable using whisperx do to alignment post transcription
    "model_name": "medium",# model name, usually "medium"
    "batch_size": 8,# batch size
    "language": None,# language of the input, optional
}

```

Output:
```python
{
    "language": , # detected language by whisperx, available using "language" key to access the output dict of the whisperx model
    "segments": , # the segments of the whisperx pipeline output dict, use "segments" key to access
}

```

## whisperx_alignment
(currently non-functional)
Input:

```python
{
    "path": , # path to the audio file in shared folder, including the shared folder name
    "segments": , # the segments of the whisperx pipeline output dict, use "segments" key to access
    "language": , # language of the input
    "batch_size": 8,# batch size
}

```

Output:
```python
{
    "word_timestamps": , # word level timestamps, should be the output of the postprocess_results() function from ctc_force_aligner
}

```

## ctc_alignment
(currently non-functional)
Input:

```python
{
    "path": , # path to the audio file in shared folder, including the shared folder name
    "transcript": , # the entire transcript of the folder as one string
    "language": , # language of the input
    "batch_size": 8,# batch size
}

```

Output:
```python
{
    "word_timestamps": , # word level timestamps, should be the output of the postprocess_results() function from ctc_force_aligner
}

```

## diarization
Input:

```python
{
       "path": , # path to the audio file in shared folder, including the shared folder name
}

```

Output:
```python
{
    "segments": , # the speaker_ts output from extracting from the rttm files, a list of [start, end, speaker number]
}

```





# Development and testing in local environment
TODO: update these to work better in local env

## Building all images
To build all images at once via docker-compose, run the following command in your terminal in the project root folder
```bash
docker-compose build
```


## Run all images at once
To run all images at once via docker-compose, run the following command in your terminal in the project root folder
```bash
docker-compose up
```

## Building individual image
To build one particular image via docker, run the following command in your terminal in the corresponding folder in the project
```bash
docker build -t t_sd_pipeline_docker-(image name) .
```

(image name) is the name of the service in the docker-compose.yml, so for example, building the api_gateway part would be:
```bash
cd api_gateway

docker build -t t_sd_pipeline_docker-api_gateway .
```

## Run individual image
To build one particular image via docker, run the following command in your terminal in the project root folder

```bash
docker run --rm --gpus all --name (container name) -p (external port number):8000 -v shared-temp:/shared t_sd_pipeline_docker-(container name)
```

(external port number) is the port number visible to program outside of the docker container. Check the docker-compose.yml file for the current assignment.

(container name) is the name of the service in the docker-compose.yml, so for example, building the api_gateway part would be:

```bash
docker run --rm --gpus all --name api_gateway -p 8070:8000 -v shared-temp:/shared t_sd_pipeline_docker-api_gateway
```

## GPU flags
```
--gpus all 
```
This flag is used if your docker container's code needs a gpu to run

# Local development and testing
## Volume vs Binding mount
In Docker, there are two common approaches to create a shared folder between containers:

1. Volume Mounts
Docker volumes are managed storage locations maintained by Docker itself. They are useful when you want:

Persistent data storage that lives beyond the lifecycle of a container

Safe sharing of data between containers

Isolation from host filesystem structure

In docker-compose.yml, a volume mount is declared like this:
```
  volumes:
    - shared-temp:/shared
```

This maps a Docker-managed volume named shared-temp to the /shared directory inside the container. The volume itself is created and managed by Docker and can be reused across services.

Below is an example of how to initiate a docker container with volume named shared-temp accessible to the container as /shared
```bash
docker run --rm --gpus all \
  --name api_gateway \
  -p 8070:8000 \
  -v shared-temp:/shared \
  t_sd_pipeline_docker-api_gateway
```

2. Bind Mounts
Bind mounts directly map a folder on the host system to a folder inside the container. This is helpful for development or sharing files from your local filesystem (e.g., a common folder in your project root) with containers.

To use a bind mount in place of the volume, you can adjust your docker run command like this:
```bash
docker run --rm --gpus all \
  --name api_gateway \
  -p 8070:8000 \
  -v "$(pwd)/common:/shared" \
  t_sd_pipeline_docker-api_gateway
```
⚠️ Ensure that the common folder exists in your project root. $(pwd) ensures an absolute path is passed to Docker.


Below is an example for editing the docker-compose.yml file to create a binding mount
```
  volumes:
    - ./common:/shared
```

** For development purposes, we can bind mount the common folder in the project foot folder as the folder for sharing large data like audio files **


# Using the pipeline for transcription and speaker diarization:

## **🚀 Sending a Request Using `curl`**
To initiate transcription, first run the pipeline (or at least initiate the api_gateway docker container)

Then run the following command in your terminal:

```bash
curl -X POST "http://localhost:8000/transcribe" \
     -H "Content-Type: application/json" \
     -d '{
           "bucket_name": "ttsfinetuning",
           "input_prefix": "Diarize-nemo/Input",
           "output_bucket": "ttsfinetuning",
           "output_prefix": "Diarize-nemo/Output",
           "output_2_bucket": "vertex-translation-input"
         }'
```

---

## **📄 Explanation of Request Parameters**
| **Parameter**        | **Description** |
|----------------------|----------------|
| `bucket_name`       | Name of the **Google Cloud Storage (GCS) bucket** where the input audio files are stored. |
| `input_prefix`      | The **folder path** inside the GCS bucket containing the audio files. |
| `output_bucket`     | The **GCS bucket** where the processed transcription results will be saved. |
| `output_prefix`     | The **destination folder path** for storing output transcriptions. |
| `output_2_bucket`   | An additional GCS bucket where another copy of the output is stored. |

---

## **✅ Expected Response**
If the request is successful, the API will return:
```json
{
  "status": "success",
  "message": "Processing completed."
}
```
If an error occurs, you may receive:
```json
{
  "status": "error",
  "message": "Bucket access failed"
}
```
or other error messages indicating an issue with file access or processing.

---

# Automated CI tests

## 1. Linting Workflow Overview

Linting is the first step of the T-SD CI/CD pipeline.

It verifies that the Python code across multiple services adheres to style guidelines (PEP8) using

**flake8.** 

If linting passes successfully for all services, the next stages (unit tests and Docker builds) can be triggered.

Linting test only triggers if any files under api_gateway/, diarization_nemo/, transcription_whisperx/ is changed, but does not count the ones in the tests/ folders

The linting workflow is divided into **four YAML files**:

1. Umbrella Workflow → .github/workflows/lint-test.yml
    
    Purpose:
    
    Coordinates linting across multiple service modules in parallel.
    If all jobs succeed, the umbrella workflow marks the linting phase as passed.
    
    Trigger Conditions:
    
    - On every push or pull request to the main branch.
    - Can also be triggered manually using workflow_dispatch.
    
    
    Steps:
    
    - **job-api_gateway** → Runs lint for the API Gateway module
    - **job-diarization_nemo** → Runs lint for the Diarization NEMO module
    - **job-transcription_whisperx** → Runs lint for the Transcription WhisperX module
    - **verify-success** → Executes only after all linting jobs complete successfully
    
    All three lint jobs run in parallel.
    The `verify-success` job depends on all three and confirms that every module passed the lint test.
    
2. Service-Specific Lint Workflows
    
    Each service module has its own independent lint workflow for modularity and reuse.
    
    They are invoked by the umbrella workflow using `workflow_call`.
    
    - .github/workflows/lint_api_gateway.yml
    - .github/workflows/lint_diarization_nemo.yml
    - .github/workflows/lint_transcription_whisperx.yml

Each of these runs independently and reports back to the umbrella workflow.

2.1 **Lint API Gateway** (`lint_api_gateway.yml`)

Purpose:

Ensures code quality and style compliance for the **API Gateway** service.


2.2 **Lint Diarization NEMO** (`lint_diarization_nemo.yml`)

Purpose:

Performs lint validation on the **Diarization NEMO** module.


2.3 **Lint Transcription WhisperX** (`lint_transcription_whisperx.yml`)

Purpose:

Validates code formatting for the **Transcription WhisperX** module.


### .flake8 Configuration:

The repository includes a .flake8 configuration file that limits linting to syntax and logical errors only, while ignoring most stylistic checks.

This ensures that linting focuses on critical issues (like unused imports, syntax mistakes, or undefined variables) without flagging minor formatting differences.

```python
[flake8]
# Only check syntax / programmatic errors, not style
select = E9, F63, F7, F82
ignore = E121, E123, E126, E226, E24, E704, W503, W504, W605
max-line-length = 120
count = true
show-source = true
statistics = true
```

---

## 2. Unit Testing

Unit Test is the second step of the T-SD CI/CD pipeline.

It runs unit tests for some of the smaller functions in the pipeline that does not have heavy overheads. It does not test any functions that relies heavily on GCP access or GPU use.

If Unit Test passes successfully for all services, the next stages (Docker builds) can be triggered.

The Unit Test workflow is divided into **four YAML files**:

 One job (the `transcription_whisperx` suite) is currently commented out because of install / CI environment issues — that’s noted where relevant.

### 1) Umbrella: **Unit Test Umbrella** (`.github/workflows/unit-test-umbrella.yml`)

Purpose

Coordinates per-service unit test runs in parallel and reports a single “unit tests passed” result when all required suites succeed. Intended to be the canonical place to determine whether the whole repo’s unit tests are green (for CI gating, notifications, follow-on workflows).

Triggers

- `workflow_dispatch` — manual run
- `workflow_run` for the workflow named `Lint Test Umbrella` with `types: [completed]` — triggers after the lint umbrella finishes (common in your pipeline to run tests only after lint passed).

Jobs

- `job-api_gateway` — calls the reusable workflow `.github/workflows/unit-test-api_gateway.yml`. Runs only if either:
    - this workflow was manually dispatched (`github.event_name == 'workflow_dispatch'`) **or**
    - the triggering `workflow_run` concluded with `'success'`.
- `job-diarization_nemo` — same conditional and uses `.github/workflows/unit-test-diarization_nemo.yml`.
- `job-transcription_whisperx` — **commented out** for now (install problems); when enabled it will behave like the other two.
- `verify-success`
    - `needs: [job-api_gateway, job-diarization_nemo]` (currently only depends on the two active jobs)
    - runs on `ubuntu-latest` and echoes "All unit test passed" when reached.

Important behavior notes

- `workflow_run` triggers once for each completed run of the source workflow. The umbrella will get an event for each completed lint run (not a single aggregated event).
- The `if` guards allow manual runs to bypass `workflow_run` semantics — good for debugging.
- **If a dependency job is skipped** (e.g., due to its own `if:` evaluating to `false`), then `verify-success` will **not** run unless you change it to `if: always()` and perform manual result checks (see recommendations).

---

### 2) Per-service reusable workflows (called by umbrella)

Each service has an independent, reusable `workflow_call` workflow that runs pytest for that service. They are invoked by `uses: ./.github/workflows/<file>.yml` in the umbrella job list.

### 2.1 `Unit Test api_gateway` (`.github/workflows/unit-test-api_gateway.yml`)

**Purpose:** Run unit tests located under `api_gateway/` (pytest).

**Triggers:**

- `workflow_dispatch` — manual runs
- `workflow_call` — callable from umbrella or other workflows

**Jobs / Steps (summary):**

- Checkout
- Setup Python (`actions/setup-python@v5`, `python-version: '3.10'`)
- Install dependencies:
    - `python -m pip install --upgrade pip`
    - `python -m pip install --no-cache-dir -r requirements.txt` (assumes `api_gateway/requirements.txt`)
    - `python -m pip install pytest`
- Run `pytest -v --maxfail=1 --disable-warnings -q` from `api_gateway/`

### 2.2 `Unit Test diarization_nemo` (`.github/workflows/unit-test-diarization_nemo.yml`)

**Purpose / triggers / structure:** identical structure to the API Gateway workflow, but runs from `diarization_nemo/` and uses that directory’s `requirements.txt`.

### 2.3 `Unit Test transcription_whisperx` (`.github/workflows/unit-test-transcription_whisperx.yml`)

**Purpose / triggers / structure:** identical style but runs tests under `transcription_whisperx/`.

**Status:** temporarily commented out in the umbrella due to installing issues; keep this workflow file in place so it can be invoked manually or re-enabled later.

## 3. Docker Image Build and Push

This workflow handles building and pushing Docker images for the three core services: **API Gateway**, **Transcription WhisperX**, and **Diarization NEMO** to **Google Artifact Registry**.

It automatically runs after the **Unit Tests** workflow completes successfully (using `workflow_run`), or it can be triggered manually from GitHub Actions.

This setup ensures Docker images are built and pushed only after all linting and testing steps have passed, keeping the deployment process consistent and reliable.

The workflow performs the following steps:

1. Trigger Conditions
    - Runs automatically when the Unit Tests workflow completes successfully.
    - Can also be triggered manually via `workflow_dispatch`.
2. Authentication and Environment Setup
    - Authenticates with **Google Cloud** using the provided service account credentials stored in the repository’s secrets (`GOOGLE_CREDENTIALS_JSON`).
    - Configures the project and enables Docker authentication for the specified Artifact Registry region.
3. Docker Build and Push
    - Builds and pushes Docker images for each microservice (`api_gateway`, `transcription_whisperx`, `diarization_nemo`) using `docker build` and `docker push`.
    - Each image is tagged and stored under the Artifact Registry path:
        
        ```python
        ${REGION}-docker.pkg.dev/${PROJECT_NAME}/${REPO_NAME}/<service_name>_gitaction:latest
        
        ```
        
    - Uses `set -e` to ensure that any failure during the build or push process stops the workflow immediately.
4. Failure Handling
    - Includes a fallback job (`prev-fail`) that runs only if the previous workflow failed, logging an appropriate message for visibility.

`github/workflows/docker-image-build.yml`




## TODO: more sections or images separated and modularized


## Section:
