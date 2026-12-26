#!/bin/bash
# run "$@" with the running pytest paused
PT=$(pgrep -f "pytest tests.*work/bt"); kill -STOP $PT
"$@"; rc=$?
kill -CONT $PT; exit $rc
