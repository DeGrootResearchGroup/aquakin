#!/bin/bash
# pause the page run while a probe runs
cd /tmp/claude-0/s/454775769116/scratchpad/d2; . ./env.sh
P=$(pgrep -f "python runpage.py"); [ -n "$P" ] && kill -STOP $P
timeout ${T:-170} python "$@"
[ -n "$P" ] && kill -CONT $P
