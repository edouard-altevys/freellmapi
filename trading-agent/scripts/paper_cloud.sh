#!/usr/bin/env bash
# Une décision de simulation, puis sauvegarde du journal dans git.
# Prévu pour une tâche planifiée toutes les 4 h sur une machine éphémère.
# N'utilise aucune clé et n'envoie aucun ordre réel.
set -euo pipefail
cd "$(dirname "$0")/.."
BRANCH="$(git rev-parse --abbrev-ref HEAD)"

git pull --quiet --ff-only origin "$BRANCH"
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
.venv/bin/python -c "import ccxt, sklearn, pandas" 2>/dev/null \
  || .venv/bin/pip install --quiet --disable-pip-version-check -r requirements.txt

.venv/bin/python -m trader step
.venv/bin/python -m trader status
.venv/bin/python -m trader check

git add state/paper.json state/paper.jsonl
git commit --quiet -m "Paper trading: $(date -u +'%Y-%m-%d %H:%M') UTC" -- state/paper.json state/paper.jsonl
for wait in 2 4 8 16 0; do
  git push --quiet origin "HEAD:$BRANCH" && exit 0
  sleep "$wait"
done
echo "ECHEC : journal non sauvegardé" >&2
exit 1
