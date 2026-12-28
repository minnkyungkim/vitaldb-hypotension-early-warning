#!/bin/sh
set -eu
umask 077
root=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cd "$root"
py="${PYTHON:-$root/.venv/bin/python}"
export PYTHONPATH="$root/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$(uname -s)" = Darwin ]; then
  lib=$("$py" -c 'import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec("sklearn").origin).parent/".dylibs")')
  export DYLD_LIBRARY_PATH="$lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
# All patient data, including derived reports, stay outside the checkout.
work=${VITALDB_WORK:-"$root/../vitaldb-private"}
mkdir -p "$work"
cd "$work"
case "$PWD/" in "$root/"*) echo 'Choose a work directory outside the repository.' >&2; exit 1;; esac
run() {
  name=$1
  shift
  echo "==> $name"
  "$py" "$root/src/$name.py" "$@"
}
batch() { for module in "$@"; do run "$module"; done; }
tests() { "$py" -m unittest discover -s "$root/tests" -q; }
pilot() {
  run cohort --download
  batch analyze report baseline compare
}
develop() {
  run fetch_train --download
  run fetch_dev --download
  batch expand_data train_expanded eval_expanded expanded_report \
    mh_fit mh_eval mh_report survival_fit survival_eval survival_report \
    frailty_oof frailty_fit frailty_eval frailty_history frailty_report \
    preop_fit preop_groups preop_eval preop_report elapsed elapsed_report \
    time_fit time_eval time_report freeze
}
holdout() {
  run freeze --verify
  run fetch_test --download
  batch final_data final_scores final_eval final_report
  tests
}
case "${1:-}" in
  test) tests ;;
  pilot) pilot ;;
  develop) develop ;;
  holdout) holdout ;;
  explore)
    # Optional post hoc analyses. Keep separate from the original holdout workflow.
    "$py" "$root/exploratory/audit.py"
    "$py" "$root/exploratory/discounted.py"
    ;;
  all) pilot; develop; holdout ;;
  *) echo "Usage: sh run.sh {test|pilot|develop|holdout|explore|all}" >&2; exit 2 ;;
esac
