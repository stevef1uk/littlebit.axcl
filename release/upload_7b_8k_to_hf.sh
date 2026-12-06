#!/usr/bin/env bash
set -euo pipefail

HF="/home/stevef/.local/bin/hf"
HF_PY="/home/stevef/.hf-cli/venv/bin/python"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="Seahop/Qwen2.5-Coder-7B-Instruct-AX8850-8K"

echo "=== Verifying HF login ==="
"$HF" auth whoami

echo "=== Creating repo $REPO (if not already present) ==="
"$HF" repo create "$REPO" --repo-type model --exist-ok

echo "=== Ensuring *.axmodel is tracked via Git LFS in .gitattributes ==="
"$HF_PY" -c '
from huggingface_hub import HfApi
repo = "Seahop/Qwen2.5-Coder-7B-Instruct-AX8850-8K"
api = HfApi()
files = api.list_repo_files(repo, repo_type="model")
txt = ""
if ".gitattributes" in files:
    p = api.hf_hub_download(repo, ".gitattributes", repo_type="model", force_download=True)
    with open(p, "r", encoding="utf-8") as f:
        txt = f.read()
if "*.axmodel " not in txt:
    lines = [txt.rstrip("\n")] if txt.strip() else []
    lines.append("*.bin filter=lfs diff=lfs merge=lfs -text")
    lines.append("*.axmodel filter=lfs diff=lfs merge=lfs -text")
    new_txt = "\n".join(lines) + "\n"
    api.upload_file(
        path_or_fileobj=new_txt.encode("utf-8"),
        path_in_repo=".gitattributes",
        repo_id=repo,
        repo_type="model",
        commit_message="Track *.bin and *.axmodel files with Git LFS",
    )
    print(repo, "updated .gitattributes")
else:
    print(repo, "already tracks *.axmodel in .gitattributes")
'

echo "=== Uploading 7B 8K model to $REPO ==="
"$HF" upload-large-folder \
  "$REPO" \
  "$ROOT/hf_qwen25_coder_7b_ax8850_8k" \
  --repo-type model \
  --exclude ".cache/**"

echo "=== Upload complete! ==="
echo "7B 8K: https://huggingface.co/$REPO"
