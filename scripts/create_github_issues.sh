#!/usr/bin/env bash
set -euo pipefail

# Create a starter issue backlog from ROADMAP.md.
#
# Default mode is a dry run. Pass --yes to create issues with gh.

REPO="${REPO:-srgangaram-swe/BigTech-LLM-Project}"
YES=0

if [[ "${1:-}" == "--yes" ]]; then
  YES=1
elif [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: $0 [--yes]"
  echo "Set REPO=owner/name to target a different repository."
  exit 0
fi

require_gh() {
  if ! command -v gh >/dev/null 2>&1; then
    echo "gh is not installed. Install GitHub CLI and run: gh auth login" >&2
    exit 1
  fi
  gh auth status >/dev/null
}

ensure_label() {
  local name="$1"
  local color="$2"
  local description="$3"
  if [[ "$YES" -eq 1 ]]; then
    gh label create "$name" --repo "$REPO" --color "$color" --description "$description" \
      >/dev/null 2>&1 || true
  else
    echo "[dry-run] label: $name"
  fi
}

issue_exists() {
  local title="$1"
  gh issue list --repo "$REPO" --state all --search "$title in:title" \
    --json title --jq '.[].title' | grep -Fxq "$title"
}

create_issue() {
  local title="$1"
  local labels="$2"
  local body="$3"

  if [[ "$YES" -eq 0 ]]; then
    echo "[dry-run] issue: $title [$labels]"
    return
  fi

  if issue_exists "$title"; then
    echo "skip existing: $title"
    return
  fi

  gh issue create \
    --repo "$REPO" \
    --title "$title" \
    --label "$labels" \
    --body "$body"
}

require_gh

ensure_label "research" "6f42c1" "Research experiments and ablations"
ensure_label "evaluation" "0e8a16" "Metrics, validation, and reporting"
ensure_label "data" "1d76db" "Datasets, loaders, and synthetic generation"
ensure_label "infra" "5319e7" "Developer tooling, CI, and scalable systems"
ensure_label "models" "d93f0b" "Model architectures and training objectives"

create_issue \
  "Add cross-subject generalization split" \
  "research,evaluation,data" \
  "Hold out subjects at evaluation time and report the within-subject vs cross-subject gap. Deliverables: config option, tests, report table field, and documentation update."

create_issue \
  "Run multi-seed SSL ablation report" \
  "research,evaluation" \
  "Use scripts/run_benchmarks.py to compare scratch, masked, contrastive, and next-window objectives over at least three seeds. Deliverables: results table, figure, confidence intervals, and notes in docs/benchmark_sweeps.md."

create_issue \
  "Add bootstrap confidence intervals and paired tests" \
  "evaluation" \
  "Add bootstrap confidence intervals for trial-level metrics and paired tests across seeds so benchmark claims include uncertainty estimates."

create_issue \
  "Implement public BCI dataset adapter" \
  "data,research" \
  "Add a RawDataset-compatible loader for a public motor-imagery dataset such as BCI Competition IV-2a, including docs and a smoke test with tiny fixture metadata."

create_issue \
  "Add streaming decoding latency benchmark" \
  "models,infra,evaluation" \
  "Simulate online window-by-window decoding, measure latency and throughput, and add a report section for real-time BCI constraints."

echo "done"
