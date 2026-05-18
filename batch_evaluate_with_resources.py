import os
import json
import csv
from datetime import datetime
from typing import Optional, Dict, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from evaluate import (
    read_text_from_path,
    save_result_to_path,
    is_diarized_timestamp_format,
    convert_diarized_to_inline,
    parse_inline,
    compute_wer_cpwer_wder,
    read_resources_json
)

def flatten_summary(data, parent_key=""):
    flat = {}
    for k, v in data.items():
        new_key = f"{parent_key}.{k}" if parent_key else k
        if isinstance(v, dict) and all(isinstance(x, (int, float)) for x in v.values()):
            flat[new_key] = v
        else:
            flat.update(flatten_summary(v, new_key))
    return flat

# ==============================
# Core batch evaluation logic
# ==============================
def batch_eval(
    hyp_dir_or_bucket: str,
    ref_dir_or_bucket: str,
    output_root_or_bucket: str,
    resources_dir_or_bucket: str
) -> Dict:
    """
    Batch evaluate all .txt files under hyp_dir_or_bucket, matched with corresponding
    reference files in ref_dir_or_bucket (same prefix or with _ref/_reference/_gt suffix).
    Supports both local paths and GCS (gs://...) using evaluate.py utilities.
    """

    timestamp = datetime.utcnow().strftime("%Y-%m-%d_%H-%M-%S")
    report_name = f"report_{timestamp}"
    report_dir = os.path.join(output_root_or_bucket, report_name)

    # Create local folder only if it's not GCS
    if not report_dir.startswith("gs://"):
        os.makedirs(report_dir, exist_ok=True)

    # Gather hyp files (local or GCS)
    if hyp_dir_or_bucket.startswith("gs://"):
        from google.cloud import storage
        client = storage.Client()
        bucket_name = hyp_dir_or_bucket.replace("gs://", "").split("/", 1)[0]
        prefix = hyp_dir_or_bucket.split("/", 1)[1] if "/" in hyp_dir_or_bucket else ""
        blobs = list(client.bucket(bucket_name).list_blobs(prefix=prefix))
        hyp_files = [b.name for b in blobs if b.name.lower().endswith(".txt")]
    else:
        hyp_files = [f for f in os.listdir(hyp_dir_or_bucket) if f.lower().endswith(".txt")]

    if not hyp_files:
        raise HTTPException(status_code=400, detail="No .txt files found under hyp/")

    results, success_files, failed_files = [], [], []

    for hyp_file in hyp_files:
        prefix = os.path.splitext(os.path.basename(hyp_file))[0]
        hyp_path = os.path.join(hyp_dir_or_bucket, hyp_file) if not hyp_dir_or_bucket.startswith("gs://") else f"gs://{bucket_name}/{hyp_file}"

        # Try to find matching ref
        matched_ref = None
        candidates = [f"{prefix}.txt", f"{prefix}_ref.txt", f"{prefix}_reference.txt", f"{prefix}_gt.txt"]
        json_candidates = [f"{prefix}.json", f"{prefix}_ref.json"]


        if ref_dir_or_bucket.startswith("gs://"):
            ref_bucket_name = ref_dir_or_bucket.replace("gs://", "").split("/", 1)[0]
            ref_prefix = ref_dir_or_bucket.split("/", 1)[1] if "/" in ref_dir_or_bucket else ""
            ref_client = storage.Client()
            ref_blobs = list(ref_client.bucket(ref_bucket_name).list_blobs(prefix=ref_prefix))
            for rb in ref_blobs:
                for c in candidates:
                    if rb.name.endswith(c):
                        matched_ref = f"gs://{ref_bucket_name}/{rb.name}"
                        break
                if matched_ref:
                    break
        else:
            for fn in os.listdir(ref_dir_or_bucket):
                if fn in candidates:
                    matched_ref = os.path.join(ref_dir_or_bucket, fn)
                    break

        if not matched_ref:
            failed_files.append(hyp_file)
            continue

        if resources_dir_or_bucket.startswith("gs://"):
            res_bucket_name = resources_dir_or_bucket.replace("gs://", "").split("/", 1)[0]
            res_prefix = resources_dir_or_bucket.split("/", 1)[1] if "/" in resources_dir_or_bucket else ""
            res_client = storage.Client()
            res_blobs = list(res_client.bucket(res_bucket_name).list_blobs(prefix=res_prefix))
            for resources in res_blobs:
                for c in json_candidates:
                    if resources.name.endswith(c):
                        matched_res = f"gs://{res_bucket_name}/{res_bucket_name.name}"
                        break
                if matched_res:
                    break
        else:
            for fn in os.listdir(resources_dir_or_bucket):
                if fn in json_candidates:
                    matched_res = os.path.join(resources_dir_or_bucket, fn)
                    break

        if not matched_res:
            failed_files.append(hyp_file)
            continue

        try:
            # Read and preprocess
            ref_text = read_text_from_path(matched_ref)
            hyp_text = read_text_from_path(hyp_path)

            if is_diarized_timestamp_format(ref_text):
                ref_text = convert_diarized_to_inline(ref_text)
            if is_diarized_timestamp_format(hyp_text):
                hyp_text = convert_diarized_to_inline(hyp_text)

            ref_pairs = parse_inline(ref_text)
            hyp_pairs = parse_inline(hyp_text)
            metrics = compute_wer_cpwer_wder(ref_pairs, hyp_pairs)
            resource_metrics = read_resources_json(matched_res)
            combined = {**metrics, **resource_metrics}

            # Save result
            result_name = f"{prefix}_result.json"
            result_path = f"{report_dir}/{result_name}"
            save_result_to_path(json.dumps(combined, indent=2), result_path)
            csv_path = f"{report_dir}/{prefix}_result.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Metric", "Value"])
                for key, value in combined.items():
                    if isinstance(value, dict):
                        for subkey, subvalue in value.items():
                            writer.writerow([f"{key}.{subkey}", subvalue])
                    else:
                        writer.writerow([key, value])

            success_files.append(hyp_file)
            results.append(combined)

        except Exception as e:
            failed_files.append(hyp_file)
            print(f"Error on {hyp_file}: {e}")

    # Aggregate
    summary_data = {}
    if results:
        summary_data = {}
        for key in results[0]:
            # If the value is a dictionary (like cpu, memory, gpu)
            if isinstance(results[0][key], dict):
                summary_data[key] = {}
                for subkey in results[0][key]:
                    values = [r[key][subkey] for r in results]
                    summary_data[key][subkey] = {
                        "avg": sum(values) / len(values),
                        "min": min(values),
                        "max": max(values),
                    }
            else:
                # Regular flat metric
                values = [r[key] for r in results]
                summary_data[key] = {
                    "avg": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                }
        # summary_data = avg
        flat_summary = flatten_summary(summary_data)

        summary_txt = (
            "Batch Evaluation Summary\n"
            f"Total files: {len(results)}\n"
            + "\n".join([
                f"{k}: avg={v['avg']:.4f}, min={v['min']:.4f}, max={v['max']:.4f}"
                for k, v in flat_summary.items()
            ])
        )
        summary_path = f"{report_dir}/summary.txt"
        save_result_to_path(summary_txt, summary_path)
       

    # Final report
    report_data = {
        "timestamp": timestamp,
        "total_files": len(hyp_files),
        "success_count": len(success_files),
        "failed_count": len(failed_files),
        "success_files": success_files,
        "failed_files": failed_files,
        "batch_metrics": summary_data,
        "report_dir": report_dir,
    }

    report_path = f"{report_dir}/report.json"
    save_result_to_path(json.dumps(report_data, indent=2), report_path)


    return report_data


# ==============================
# FastAPI Endpoint
# ==============================
app = FastAPI(title="Batch WER Evaluation API")

class BatchEvalRequest(BaseModel):
    hyp_dir_or_bucket: str
    ref_dir_or_bucket: str
    output_root_or_bucket: str = "results"
    resources_dir_or_bucket: str 


@app.post("/batch-evaluate")
async def batch_evaluate(request: BatchEvalRequest):
    try:
        report = batch_eval(
            request.hyp_dir_or_bucket,
            request.ref_dir_or_bucket,
            request.output_root_or_bucket,
            request.resources_dir_or_bucket
        )
        return {"status": "success", "report": report}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==============================
# Local CLI
# ==============================
if __name__ == "__main__":
    import sys, uvicorn

    if len(sys.argv) == 5:
        hyp_dir, ref_dir, out_dir, resources_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
        print("\n============================")
        print("Starting Local Batch Evaluation")
        print("============================")
        print(f"Hypothesis directory (model outputs): {hyp_dir}")
        print(f"Reference directory (ground truth):   {ref_dir}")
        print(f"Resources directory: {resources_dir} ")
        print(f"Results will be saved under:          {out_dir}\n")

        result = batch_eval(hyp_dir, ref_dir, out_dir,resources_dir)

        print("\n============================")
        print("Batch Evaluation Completed")
        print("============================")
        print(f"Total files processed: {result['total_files']}")
        print(f"Successful evaluations: {result['success_count']}")
        print(f"Failed evaluations:     {result['failed_count']}\n")

        report_dir = result["report_dir"]
        print("Generated files:")
        print(f"  ├─ {report_dir}/summary.txt   ← Average metrics (WER, cpWER, WDER)")
        print(f"  ├─ {report_dir}/report.json   ← Full metadata (success, fail, avg)")
        print(f"  └─ {report_dir}/*_result.json ← Individual file results\n")
        print(f"  └─ {report_dir}/*_result.csv ← Individual file results in CSV format\n")

        print("Summary of average metrics:")
        for k, v in result.get("average_metrics", {}).items():
            print(f"  {k}: avg={v['avg']:.4f}, min={v['min']:.4f}, max={v['max']:.4f}")


        print("\nAll results saved successfully.\n")

    else:
        print("Usage:")
        print("  python batch_evaluate_api.py <hyp_dir> <ref_dir> <output_dir>")
        print("\nExample:")
        print("  python batch_evaluate_api.py hyp ref results")
        print("\nDescription:")
        print("  <hyp_dir>     Folder containing hypothesis .txt files (model outputs).")
        print("  <ref_dir>     Folder containing reference .txt files (ground truth).")
        print("  <output_dir>  Destination folder for generated reports and summaries.")
        print("  <resources_dir>  Folder containing resources .json files.")