
"""Master automation pipeline for Stack Overflow tag prediction."""

from pathlib import Path
from datetime import datetime, timezone
import subprocess
import argparse
import sys
import json
import time


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

SRC_DIR = ROOT / "src"

REPORT_DIR = ROOT / "reports" / "automation"

REPORT_PATH = REPORT_DIR / "pipeline_report.json"


# ==================================================
# 2. EXECUTE PIPELINE STEP
# ==================================================

def run_step(name, script, extra_args=None):

    print("\n" + "=" * 60, flush=True)
    print(name, flush=True)
    print("=" * 60, flush=True)

    start_time = time.perf_counter()

    command = [
        sys.executable,
        str(SRC_DIR / script)
    ]

    if extra_args:
        command.extend(extra_args)

    result = subprocess.run(
        command,
        cwd=ROOT
    )

    duration = round(
        time.perf_counter() - start_time,
        2
    )

    status = (
        "SUCCESS"
        if result.returncode == 0
        else "FAILED"
    )

    print(f"\nStep status: {status}")
    print(f"Duration: {duration} seconds")

    return {
        "step": name,
        "script": script,
        "status": status,
        "return_code": result.returncode,
        "duration_seconds": duration
    }


# ==================================================
# 3. SAVE PIPELINE REPORT
# ==================================================

def save_report(report):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = REPORT_PATH.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    temporary_path.replace(REPORT_PATH)


# ==================================================
# 4. MAIN PIPELINE
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ingest-only",
        action="store_true",
        help="Run data ingestion without retraining"
    )

    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Force model retraining"
    )

    args = parser.parse_args()

    if args.ingest_only and args.force_retrain:
        parser.error(
            "Cannot combine --ingest-only and --force-retrain"
        )

    start_time = time.perf_counter()

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    print("\nSTACK OVERFLOW TAG PREDICTION")
    print("AUTOMATED MLOPS PIPELINE")
    print("=" * 60)

    steps = []

    pipeline_status = "SUCCESS"

    try:

        # STEP 1: DATA INGESTION

        ingestion = run_step(
            "STEP 1: DATA INGESTION",
            "ChatGPT_ingest_data.py"
        )

        steps.append(ingestion)

        if ingestion["status"] != "SUCCESS":

            pipeline_status = "FAILED"

            print(
                "\nIngestion failed. "
                "Model retraining cancelled."
            )

        # STEP 2: MODEL RETRAINING

        elif not args.ingest_only:

            extra_args = (
                ["--force"]
                if args.force_retrain
                else []
            )

            retraining = run_step(
                "STEP 2: MODEL RETRAINING",
                "ChatGPT_auto_retrain.py",
                extra_args
            )

            steps.append(retraining)

            if retraining["status"] != "SUCCESS":

                pipeline_status = "FAILED"

        else:

            print("\nIngestion-only mode.")
            print("Model retraining not requested.")

    except Exception as error:

        pipeline_status = "FAILED"

        steps.append({
            "status": "FAILED",
            "error": str(error)
        })

    # GENERATE FINAL REPORT

    duration = round(
        time.perf_counter() - start_time,
        2
    )

    report = {
        "started_at": started_at,

        "completed_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "pipeline_status": pipeline_status,

        "mode": (
            "ingestion_only"
            if args.ingest_only
            else "full_pipeline"
        ),

        "force_retrain": args.force_retrain,

        "duration_seconds": duration,

        "steps": steps,

        "automatic_deployment": False
    }

    save_report(report)

    print("\nPIPELINE EXECUTION SUMMARY")
    print("=" * 60)

    for step in steps:

        print(
            f"{step.get('step', 'Pipeline')}: "
            f"{step['status']}"
        )

    print("\nOverall pipeline status:", pipeline_status)

    print("Total duration:", duration, "seconds")

    print("Automatic deployment: DISABLED")

    print("Pipeline report saved:", REPORT_PATH)

    if pipeline_status == "FAILED":

        sys.exit(1)


if __name__ == "__main__":
    main()
