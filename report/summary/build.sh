#!/bin/bash
# Build report/summary/summary.pdf: the two charts from results/*.json, then LaTeX (tectonic).
set -euo pipefail
cd "$(dirname "$0")"
python3 figures.py
tectonic --keep-logs summary.tex > /dev/null
grep -c "Overfull" summary.log | sed 's/^/overfull boxes: /' || true
rm -f summary.log
pdfinfo summary.pdf | grep Pages
