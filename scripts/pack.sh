#!/usr/bin/env bash
# Package a tracker's results for submission to the VOTSp2026 evaluation server,
# and sanitize the manifest (blank the local `paths`, which the server does not
# use and which would otherwise leak your absolute filesystem path).
#
#   bash scripts/pack.sh AnthroLocoTrack
#
# Produces: submission_<TRACKER>.zip in the repo root.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
TRACKER="${1:-AnthroLocoTrack}"
WS="$REPO/workspace"

echo "[pack] packing $TRACKER ..."
vot pack --workspace "$WS" "$TRACKER"

# vot writes the archive into the workspace as <TRACKER>_<timestamp>.zip.
RAW="$(ls -t "$WS"/${TRACKER}_*.zip 2>/dev/null | head -1)"
[[ -n "$RAW" ]] || { echo "[pack] ERROR: packed archive not found"; exit 1; }
OUT="$REPO/submission_${TRACKER}.zip"

python - "$RAW" "$OUT" <<'PY'
import sys, zipfile, yaml
src, out = sys.argv[1], sys.argv[2]
zin = zipfile.ZipFile(src)
manifest = yaml.safe_load(zin.read("manifest.yml").decode())
# Blank local paths (informational only; not used by the scoring server).
if isinstance(manifest.get("configuration"), dict):
    manifest["configuration"]["paths"] = ""
new_manifest = yaml.dump(manifest, default_flow_style=False, sort_keys=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        zout.writestr(item, new_manifest if item.filename == "manifest.yml" else zin.read(item.filename))
zin.close()
text = zipfile.ZipFile(out).read("manifest.yml").decode()
print("[pack] sanitized manifest. configuration.paths is now blank.")
assert "/" not in yaml.safe_load(text)["configuration"]["paths"], "paths not blanked!"
print(f"[pack] wrote {out}")
PY

echo "[pack] done -> submission_${TRACKER}.zip"
echo "[pack] (NOT submitted. Upload manually to the evaluation server if desired.)"
