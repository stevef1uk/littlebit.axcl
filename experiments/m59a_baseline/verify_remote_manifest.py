"""Verify a local manifest against the deployed Raspberry Pi directory."""

import argparse
import json
import subprocess
from pathlib import Path


HOST = "stevef@192.168.1.60"
DESTINATION = "/home/stevef/dev/littlebit.axcl/models/qwen_coder_14b_s4_ctx1024"


def remote_file(path):
    command = [
        "ssh", "-o", "BatchMode=yes", HOST,
        "sha256sum", "--", f"{DESTINATION}/{path}",
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        return None
    digest, returned_path = result.stdout.strip().split(maxsplit=1)
    if not returned_path.endswith(f"/{path}"):
        raise RuntimeError(f"Unexpected remote path: {returned_path}")
    size_result = subprocess.run(
        [
            "ssh", "-o", "BatchMode=yes", HOST,
            "stat", "-c", "%s", "--", f"{DESTINATION}/{path}",
        ],
        capture_output=True, text=True, check=False,
    )
    if size_result.returncode != 0:
        return None
    return int(size_result.stdout.strip()), digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    missing = []
    mismatches = []
    verified = 0
    for entry in manifest["files"]:
        actual = remote_file(entry["path"])
        if actual is None:
            missing.append(entry["path"])
            continue
        size, digest = actual
        if size != entry["bytes"] or digest != entry["sha256"]:
            mismatches.append({
                "path": entry["path"],
                "expected_bytes": entry["bytes"],
                "actual_bytes": size,
                "expected_sha256": entry["sha256"],
                "actual_sha256": digest,
            })
            continue
        verified += 1

    summary = {
        "source": manifest["source"],
        "expected_files": manifest["file_count"],
        "expected_bytes": manifest["total_bytes"],
        "verified_files": verified,
        "missing_files": missing,
        "hash_or_size_mismatches": mismatches,
        "status": (
            "PASS" if not missing and not mismatches else "FAIL"
        ),
    }
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
