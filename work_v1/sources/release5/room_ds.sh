# room_ds.sh, sourced by go_ds.sh and back_ds.sh (coordinator 12-23 review): host room for the DeepSeek start that
# follows. Live's engram holder checks strictly (the whole 189 GiB table plus the floor of 50 against MemAvailable), so a
# go or a way back starts only when MemAvailable plus live's own anon memory (back once live is down) is at least
# ROOM_NEED_GIB (242 plus 8 reserve). The compile containers are frozen for the moment of each check and always unfrozen
# (ones left paused by an earlier kill go on first). wait_room tries for ROOM_WAIT_S (10 minutes) and returns 1 when the
# room never came: the caller then does nothing. wait_idle_ds: no client on live's port for 3 readings (IDLE_WAIT_S, 900 s,
# as the swap tool's own wait), so the room is read right before the swap tool stops live. live_up: the live containers up.
ROOM_NEED_GIB="${ROOM_NEED_GIB:-250}"; ROOM_WAIT_S="${ROOM_WAIT_S:-600}"; ROOM_STEP_S="${ROOM_STEP_S:-10}"
MEMINFO="${MEMINFO:-/proc/meminfo}"; CGROOT="${CGROOT:-/sys/fs/cgroup/system.slice}"; LIVE_C="${LIVE_C:-banz-f1-dsv41-tp4-a}"
SESSION_LOCK="${SESSION_LOCK:-/mnt/data2/Deletable Test/speed4-orch/session.lock}"
IDLE_WAIT_S="${IDLE_WAIT_S:-900}"; IDLE_STEP_S="${IDLE_STEP_S:-2}"; LIVE_PORT="${LIVE_PORT:-18275}"
ROOM_COMPILES='^(onecat-bridge-nocard|fwlive-build-|attnfloor-qt-)'  # as speed4-orch/boot_room.sh
ROOM_FROZEN=()

room_thaw() {
  local c
  for c in "${ROOM_FROZEN[@]}"; do docker unpause "$c" >/dev/null 2>&1; done
  ROOM_FROZEN=()
}

room_gib() {  # MemAvailable plus the anon memory of live's container, whole GiB
  local id anon=0
  id="$(docker inspect -f '{{.Id}}' "$LIVE_C" 2>/dev/null)"
  [ -n "$id" ] && anon="$(awk '/^anon /{print $2}' "$CGROOT/docker-$id.scope/memory.stat" 2>/dev/null)"
  awk -v a="${anon:-0}" '/^MemAvailable:/{print int(($2 * 1024 + a) / 1073741824)}' "$MEMINFO"
}

room_once() {  # prints the room seen with the compile containers frozen; they go on again before it returns
  local c room
  trap room_thaw EXIT; trap 'room_thaw; exit 1' INT TERM HUP  # this runs in $( ), so the traps are its own
  for c in $(docker ps --format '{{.Names}}' | grep -E "$ROOM_COMPILES"); do
    docker pause "$c" >/dev/null 2>&1 && ROOM_FROZEN+=("$c")
  done
  room="$(room_gib)"
  room_thaw
  echo "${room:-0}"
}

wait_room() {
  local end=$((SECONDS + ROOM_WAIT_S)) room c
  for c in $(docker ps -a --filter status=paused --format '{{.Names}}' | grep -E "$ROOM_COMPILES"); do
    docker unpause "$c" >/dev/null 2>&1  # left paused by a check that was killed
  done
  while :; do
    room="$(room_once)"
    [ "$room" -ge "$ROOM_NEED_GIB" ] && { echo "$(date +%T) room ${room} GiB (want ${ROOM_NEED_GIB})"; return 0; }
    [ "$SECONDS" -lt "$end" ] || break
    sleep "$ROOM_STEP_S"
  done
  echo "$(date +%T) room ${room} GiB after ${ROOM_WAIT_S} s, want ${ROOM_NEED_GIB}"
  return 1
}

wait_idle_ds() {
  local end=$((SECONDS + IDLE_WAIT_S)) quiet=0
  while :; do
    if ss -Htn state established "sport = :${LIVE_PORT}" | grep -q .; then quiet=0; else quiet=$((quiet + 1)); fi
    [ "$quiet" -ge 3 ] && return 0
    [ "$SECONDS" -lt "$end" ] || { echo "$(date +%T) clients on port ${LIVE_PORT} for ${IDLE_WAIT_S} s"; return 1; }
    sleep "$IDLE_STEP_S"
  done
}

live_up() {  # the live containers (its name and kept copies) that are running, or "none"
  local n up=()
  for n in $(docker ps -a --format '{{.Names}}' | grep -E "^${LIVE_C}(-|\$)"); do
    [ "$(docker inspect "$n" --format '{{.State.Running}}' 2>/dev/null)" = true ] && up+=("$n")
  done
  echo "${up[*]:-none}"
}
