#!/bin/bash
# Load the modules the venv was built with and activate it. Sourced by setup_env.sh
# and by every job script, so login and compute nodes see the same Python.
# UCL's guidance: load the base python module before activating a virtualenv built
# on it, otherwise libpython is not found.

PPA_STACK_MODULES=${PPA_STACK_MODULES:-"ucl-stack/2026-07 default-modules/2026-07"}
PPA_PYTHON_MODULE=${PPA_PYTHON_MODULE:-python/3.11.6}
VENV=${VENV:-$HOME/venvs/ppa}

# Module init scripts are not written for `set -u`; relax it while they run.
case $- in *u*) _ppa_had_u=1; set +u ;; *) _ppa_had_u=0 ;; esac

if ! type module >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source /etc/profile
fi
# shellcheck disable=SC2086  # several module names on purpose
module load $PPA_STACK_MODULES "$PPA_PYTHON_MODULE"

if [ -f "$VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi

[ "$_ppa_had_u" = 1 ] && set -u
unset _ppa_had_u
