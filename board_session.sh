#!/bin/zsh
# board_session.sh -- every board measurement the report needs, for ONE uploaded version of the sketch.
#   PORT=/dev/cu.usbmodemXXXX ./board_session.sh before    door_logic.h with DOOR_LOGIC_V2 0 uploaded  (about 11 min)
#   PORT=/dev/cu.usbmodemXXXX ./board_session.sh after     door_logic.h with DOOR_LOGIC_V2 1 uploaded  (about 12 min)
#   PORT=/dev/cu.usbmodemXXXX ./board_session.sh setup     only sets placement and kernel: do this after EVERY reset
# For "after", start the hub first (two other terminals, see TEAM25_NOTES.md).
set -e
cd "$(dirname "$0")"; PY=.venv/bin/python
[[ -z "$PORT" ]] && { $PY board_link.py ports; echo "set PORT=... (the USB port, not the COM/UART one)"; exit 1; }
[[ "$1" == before || "$1" == after || "$1" == setup ]] || { echo "say before, after or setup"; exit 1; }
send() { r=$($PY board_link.py --port $PORT send "$1"); echo "$1 -> $r"; [[ "$r" == ERR* ]] && exit 1; return 0; }
got=$($PY board_link.py --port $PORT info | tr -s " "); echo "$got" | grep -E "_model|espnn|word_hop|gest_need"
if [[ "$1" == before ]]; then [[ "$got" == *"word_hop 10"* ]] || { echo "this is not the kit logic: set DOOR_LOGIC_V2 to 0 and upload"; exit 1; }
else [[ "$got" == *"gest_need 11"* ]] || { echo "this is not our final logic: set DOOR_LOGIC_V2 to 1 and upload"; exit 1; }; fi
# the board starts with weights in flash and kernel c after every reset
for m in word gesture; do send "PLACE $m sram"; send "KERNEL $m simd"; done
[[ "$1" == setup ]] && exit 0
if [[ "$1" == before ]]; then
  for d in 1 2; do $PY play_scene.py --team 25 --port $PORT --day $d --tag before --note "kit door logic and settings; qat8 models, sram, simd"; done
else
  $PY board_check.py --port $PORT
  curl -sf localhost:8000/health >/dev/null || { echo "start the hub first"; exit 1; }
  for d in 1 2; do $PY play_scene.py --team 25 --port $PORT --day $d --hub http://localhost:8000 --tag final --note "our averaging + one-decision logic; same models, sram, simd"; done
fi
