#!/usr/bin/env bash
# Install the agent framework into an existing repo without clobbering anything.
#
# Usage:
#   scripts/install-agent-framework.sh [--dry-run] [--labels] [--from-github] [TARGET_DIR]
#
# Behavior:
#   - Files that already exist in the target are SKIPPED, never overwritten.
#   - .gitignore: missing lines from the baseline are appended.
#   - README.md: the FRAMEWORK.md section is appended once (created if no README).
#   - .env.example: copied only if absent.
#   - .gitattributes: missing merge=union lines are appended if the file exists.
#   - CONVERSATIONS.md and docs/conversations/TEMPLATE.md are installed like any other file.
#   - --labels creates the skip-ledger and brief-change-approved labels via gh.
#   - --from-github downloads the latest files from joe51111jwd/agent-framework
#     (override with AGENT_FRAMEWORK_REPO and AGENT_FRAMEWORK_REF). Requires gh
#     auth, because the repo is private. You can also pipe the script:
#     gh api repos/joe51111jwd/agent-framework/contents/scripts/install-agent-framework.sh --jq .content | base64 -d | bash -s -- --from-github .
#
# Without --from-github, source is the folder that contains this script's parent.

set -euo pipefail

DRY=0
LABELS=0
FROM_GH=0
TARGET=""
REPO="${AGENT_FRAMEWORK_REPO:-joe51111jwd/agent-framework}"
REF="${AGENT_FRAMEWORK_REF:-main}"

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --labels)  LABELS=1 ;;
    --from-github) FROM_GH=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *)         TARGET="$arg" ;;
  esac
done
TARGET="${TARGET:-.}"

CLEANUP=""
cleanup() { if [ -n "$CLEANUP" ]; then rm -rf "$CLEANUP"; fi; }
trap cleanup EXIT

if [ "$FROM_GH" -eq 1 ]; then
  if ! command -v gh >/dev/null 2>&1; then
    echo "gh is required for --from-github (the source repo is private)." >&2
    exit 1
  fi
  CLEANUP="$(mktemp -d)"
  echo "Downloading $REPO@$REF ..."
  if ! gh api "repos/${REPO}/tarball/${REF}" | tar -xz -C "$CLEANUP"; then
    echo "Failed to download $REPO@$REF. Is gh authenticated, and does that repo exist?" >&2
    exit 1
  fi
  SRC="$(find "$CLEANUP" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  if [ -z "$SRC" ] || [ ! -f "$SRC/AGENTS.md" ]; then
    echo "Downloaded tarball did not look like the agent framework." >&2
    exit 1
  fi
else
  SCRIPT_PATH="${BASH_SOURCE[0]:-}"
  if [ -z "$SCRIPT_PATH" ] || [ ! -f "$SCRIPT_PATH" ]; then
    echo "Cannot find the framework files next to this script. Re-run with --from-github." >&2
    exit 1
  fi
  SRC="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
fi

[ -d "$TARGET" ] || { echo "Target not found: $TARGET" >&2; exit 1; }
TARGET="$(cd "$TARGET" && pwd)"

if [ "$FROM_GH" -eq 0 ] && [ "$SRC" = "$TARGET" ]; then
  echo "Source and target are the same folder. Pass a target repo path, or use --from-github." >&2
  exit 1
fi

run() { if [ "$DRY" -eq 1 ]; then echo "  [dry-run] $*"; else "$@"; fi; }

copied=0; skipped=0

copy_file() {
  local rel="$1"
  if [ ! -f "$SRC/$rel" ]; then echo "  missing in source: $rel" >&2; return; fi
  if [ -e "$TARGET/$rel" ]; then
    echo "  skip (exists): $rel"; skipped=$((skipped+1)); return
  fi
  run mkdir -p "$(dirname "$TARGET/$rel")"
  run cp "$SRC/$rel" "$TARGET/$rel"
  echo "  add: $rel"; copied=$((copied+1))
}

echo "Installing agent framework into $TARGET"
echo "Source: ${SRC}"
[ "$DRY" -eq 1 ] && echo "(dry run, nothing will be written)"

FILES=(
  AGENTS.md
  HANDOFF.md
  LEDGER.md
  CHECKLIST.md
  RULES.md
  PROJECT_BRIEF.md
  BRIEF_CHANGES.md
  PLAN.md
  BOARD.md
  DECISIONS.md
  FRAMEWORK.md
  CLAUDE.md
  GEMINI.md
  CHAT.md
  CONVERSATIONS.md
  .env.example
  .gitattributes
  .cursor/rules/agent-framework.mdc
  .github/copilot-instructions.md
  .github/pull_request_template.md
  .github/workflows/agent-docs-check.yml
  docs/chat-archive/.gitkeep
  docs/conversations/TEMPLATE.md
)
for f in "${FILES[@]}"; do copy_file "$f"; done

# .gitattributes: if it already existed, append any missing merge=union lines
if [ -e "$TARGET/.gitattributes" ] && [ -f "$SRC/.gitattributes" ]; then
  ga_added=0
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in ""|\#*) continue ;; esac
    if ! grep -qxF -- "$line" "$TARGET/.gitattributes"; then
      if [ "$DRY" -eq 1 ]; then
        echo "  [dry-run] would append to .gitattributes: $line"
      else
        [ -n "$(tail -c1 "$TARGET/.gitattributes")" ] && echo >> "$TARGET/.gitattributes"
        echo "$line" >> "$TARGET/.gitattributes"
      fi
      ga_added=$((ga_added+1))
    fi
  done < "$SRC/.gitattributes"
  [ "$ga_added" -gt 0 ] && echo "  merge: .gitattributes (+$ga_added lines)"
fi

# .gitignore: append missing lines
if [ -e "$TARGET/.gitignore" ]; then
  added=0
  tmp="$(mktemp)"
  while IFS= read -r line || [ -n "$line" ]; do
    [ -z "$line" ] && continue
    case "$line" in \#*) continue ;; esac
    if ! grep -qxF -- "$line" "$TARGET/.gitignore"; then
      echo "$line" >> "$tmp"; added=$((added+1))
    fi
  done < "$SRC/.gitignore"
  if [ "$added" -gt 0 ]; then
    if [ "$DRY" -eq 1 ]; then
      echo "  [dry-run] would append $added lines to .gitignore"
    else
      [ -n "$(tail -c1 "$TARGET/.gitignore")" ] && echo >> "$TARGET/.gitignore"
      { echo ""; echo "# agent-framework baseline"; cat "$tmp"; } >> "$TARGET/.gitignore"
      echo "  merge: .gitignore (+$added lines)"
    fi
  else
    echo "  skip (nothing to merge): .gitignore"
  fi
  rm -f "$tmp"
else
  copy_file .gitignore
fi

# README.md: append the framework section once
MARK="<!-- agent-framework:start -->"
if [ -e "$TARGET/README.md" ]; then
  if grep -qF "$MARK" "$TARGET/README.md"; then
    echo "  skip (section present): README.md"
  elif [ "$DRY" -eq 1 ]; then
    echo "  [dry-run] would append framework section to README.md"
  else
    { echo ""; echo "$MARK"; cat "$SRC/FRAMEWORK.md"; echo "<!-- agent-framework:end -->"; } >> "$TARGET/README.md"
    echo "  merge: README.md (framework section appended)"
  fi
else
  if [ "$DRY" -eq 1 ]; then
    echo "  [dry-run] would create README.md"
  else
    { echo "# $(basename "$TARGET")"; echo ""; echo "$MARK"; cat "$SRC/FRAMEWORK.md"; echo "<!-- agent-framework:end -->"; } > "$TARGET/README.md"
    echo "  add: README.md"
  fi
fi

if [ "$LABELS" -eq 1 ]; then
  if command -v gh >/dev/null 2>&1; then
    echo "Creating labels (ignore 'already exists')"
    ( cd "$TARGET" && {
      run gh label create skip-ledger --description "No ledger/handoff update needed" --color BFD4F2 || true
      run gh label create brief-change-approved --description "Human approved a brief change" --color D93F0B || true
    } )
  else
    echo "gh not found. Create labels manually: skip-ledger, brief-change-approved" >&2
  fi
fi

echo ""
echo "Done. Added $copied, skipped $skipped existing."
echo "Next: review the diff, commit on a branch, open a PR, then tell your agent: read AGENTS.md and start."
echo "Also: make 'agent-docs-check' a required status check on main."
