#!/usr/bin/env bash
set -e

# Copy logs + best_model_ema.pth (or best_model.pth) into checkpoints/<exp_name>/ and push to GitHub.
# Usage:
#   GITHUB_TOKEN=ghp_xxx GIT_USER="Your Name" GIT_EMAIL="you@example.com" \
#     bash scripts/colab/push_best_checkpoint.sh /kaggle/working/taco_log/causal_diff_action_slot/<exp_name>

SRC_DIR="${1:-}"
if [ -z "${SRC_DIR}" ] || [ ! -d "${SRC_DIR}" ]; then
  echo "Usage: bash scripts/colab/push_best_checkpoint.sh <path_to_run_log_dir>"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EXP_NAME="$(basename "${SRC_DIR}")"
DEST_DIR="${REPO_ROOT}/checkpoints/${EXP_NAME}"

mkdir -p "${DEST_DIR}"

# Copy logs and best checkpoint only (never last_checkpoint.pth)
for fname in mAP.txt mAP_report.txt curve.png best_model_ema.pth; do
  if [ -f "${SRC_DIR}/${fname}" ]; then
    cp -f "${SRC_DIR}/${fname}" "${DEST_DIR}/"
  fi
done

# Fallback to best_model.pth if EMA checkpoint does not exist
if [ ! -f "${DEST_DIR}/best_model_ema.pth" ] && [ -f "${SRC_DIR}/best_model.pth" ]; then
  cp -f "${SRC_DIR}/best_model.pth" "${DEST_DIR}/"
fi

echo "Prepared files in ${DEST_DIR}:"
ls -lh "${DEST_DIR}"

# Safety check: ensure no file exceeds 95MB (GitHub limit is 100MB)
LARGE_FILES="$(find "${DEST_DIR}" -type f -size +95M)"
if [ -n "${LARGE_FILES}" ]; then
  echo "ERROR: File(s) exceed 95MB GitHub limit:"
  echo "${LARGE_FILES}"
  exit 1
fi

cd "${REPO_ROOT}"
if [ -n "${GIT_USER:-}" ]; then git config user.name "${GIT_USER}"; fi
if [ -n "${GIT_EMAIL:-}" ]; then git config user.email "${GIT_EMAIL}"; fi

BRANCH="$(git branch --show-current)"
git add "checkpoints/${EXP_NAME}"
if git diff --cached --quiet; then
  echo "Nothing new to commit in checkpoints/${EXP_NAME}."
  exit 0
fi

git commit -m "chore(ckpt): upload best checkpoint and logs for ${EXP_NAME}"

if [ -n "${GITHUB_TOKEN:-}" ]; then
  REMOTE_URL="$(git remote get-url origin)"
  # Inject token into https://github.com/... URL without echoing it
  AUTH_URL="${REMOTE_URL/https:\/\//https:\/\/x-access-token:${GITHUB_TOKEN}@}"
  git push "${AUTH_URL}" "${BRANCH}"
else
  git push origin "${BRANCH}"
fi

echo "Uploaded checkpoints/${EXP_NAME} to branch ${BRANCH}!"
