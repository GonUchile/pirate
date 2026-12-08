#!/bin/bash
# Full 256-beam chain: X-engine senders → pirate (server) → grouper v2 → FETCH stage → baseband sifter
#
#   X-engine(s) --TCP, pirate protocol--> pirate --DM-time map--> grouper v2 --events--> fetch_stage --> baseband_sifter
#                                           | raw ring (WriteFiles)               | map windows      |
#                                           +-------------------------------------+------------------+--> fetch_model (FETCH, FP16)
#
# Usage (from any folder):
#   MODE=xnode RX="IP_A:5000,IP_B:5001" ./run_chain.sh OUT      # real X-engine (kotekan pirateNetworkSend), one receiver per shard
#   MODE=local ./run_chain.sh OUT                              # validation with the test emitter on this machine
# Optional variables:
#   DURATION      seconds of running once data arrive (default 600)
#   GROUPER_T     minimum S/N of the events the grouper sends (default 7.5: with 256 beams, 7 gives ~1900 noise events/h)
#   GROUPER_MODE  v2 (join by t_top, send each chunk at once) or track (join by dispersion trajectory, one chunk late)
#   SNR_FETCH     minimum S/N to classify with FETCH (default 7.5)
#   CUT           minimum p_frb for the baseband flag (default 0.2171 = 95 % recall of T11c)
#   DM_BB         maximum DM for the baseband flag (default 1000)
#   BUFFER_S      seconds of the X-node baseband ring buffer (default 39.7, V1 estimate)
#   LIMIT         (local mode) .fil files per set sent by the emitter (default 2)
#   RING          raw ring chunks (default 20 in xnode mode, 12 in local mode)
#   CHARTS_PIRATE_ENV  pirate environment (default: the one where pirate_frb is in the PATH, e.g. after conda activate)
#   CHARTS_FETCH_ENV   environment with TensorFlow + the FETCH fork (required)
#   FETCH_MODEL_DIR    folder with the T11c weights: final.h5 and metrics.json or metricas.json (required)
#   CHARTS_SET_DIR     (local mode) simulated group 3 on the real grid (required in local mode)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
CHARTS=$(cd "$HERE/../charts" && pwd)
OUT=$(realpath -m "$1"); shift
MODE=${MODE:-xnode}
DURATION=${DURATION:-600}
if [ -n "${CHARTS_PIRATE_ENV:-}" ]; then PIRENV=$CHARTS_PIRATE_ENV
elif command -v pirate_frb > /dev/null; then PIRENV=$(dirname "$(dirname "$(command -v pirate_frb)")")
else echo "ERROR: pirate_frb not found: conda activate its environment or export CHARTS_PIRATE_ENV"; exit 1; fi
FETCHENV=${CHARTS_FETCH_ENV:?export CHARTS_FETCH_ENV=/path/to/the/environment/with/TensorFlow/and/FETCH}
: "${FETCH_MODEL_DIR:?export FETCH_MODEL_DIR=/path/to/the/T11c/weights (final.h5, metrics.json)}"
export FETCH_MODEL_DIR
PYPIR=$PIRENV/bin/python
PIRATE=$PIRENV/bin/pirate_frb
PYFETCH=$FETCHENV/bin/python
SP=$(ls -d $FETCHENV/lib/python3*/site-packages 2>/dev/null | head -1)
DD=$HERE/configs/dedispersion_256b.yml
export PATH=$PIRENV/bin:$PATH
mkdir -p "$OUT/windows" /dev/shm/pirate_fetch /dev/shm/pirate_ssd
cd "$OUT"
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/launcher.log"; }

# --- checks ---
[ -x "$PIRATE" ] || { log "ERROR: $PIRATE not found (CHARTS_PIRATE_ENV)"; exit 1; }
[ -x "$PYFETCH" ] || { log "ERROR: $PYFETCH not found (CHARTS_FETCH_ENV)"; exit 1; }
if pgrep -f "pirate_frb run serve[r]" >/dev/null || pgrep -f "07_emitter/emitte[r].py" >/dev/null \
   || ss -ltn | grep -qE ':(5000|5001|5002|5003|6000|7000|7500|7600|7650) '; then
    log "ERROR: another pirate run or busy ports (5000-5003, 6000, 7000, 7500, 7600, 7650); aborting"
    exit 1
fi
# raw ring: 20 chunks (43.7 s, FETCH up to DM 1107) with the X-engine; 12 (26.2 s) in local mode, because the test
# emitter takes ~35 GB and with 20 the machine swaps
if [ "$MODE" = "local" ]; then RING=${RING:-12}; EXTRA=35; else RING=${RING:-20}; EXTRA=0; fi
HOSTMEM=$(( 121 + (RING * 542 + 99) / 100 + 4 ))          # tree history + ring (5.42 GiB per chunk) + margin
FREE=$(free -g | awk '/Mem:/ {print $7}')
if [ "$FREE" -lt $(( HOSTMEM + EXTRA + 20 )) ]; then
    log "ERROR: $FREE GiB of RAM available; ~$(( HOSTMEM + EXTRA + 20 )) GiB needed (pirate $HOSTMEM + emitter $EXTRA + 20); aborting"
    exit 1
fi
if [ "$MODE" = "xnode" ]; then
    [ -n "${RX:-}" ] || { log "ERROR: in xnode mode set RX=\"IP_A:5000,IP_B:5001\" (search-node IPs, one per sender)"; exit 1; }
    for d in ${RX//,/ }; do
        ip=${d%:*}
        ip -4 -o addr | grep -q " $ip/" || { log "ERROR: IP $ip is not on any interface of this machine (ip -4 addr)"; exit 1; }
    done
    LIST=$(echo "$RX" | sed "s/[^,]*/'&'/g; s/,/, /g")
elif [ "$MODE" = "local" ]; then
    LIST="'127.0.0.1:5000', '127.0.0.1:5001', '127.0.0.1:5002', '127.0.0.1:5003'"
    [ -n "${CHARTS_SET_DIR:-}" ] || { log "ERROR: in local mode export CHARTS_SET_DIR=/path/to/group3 (real grid)"; exit 1; }
else
    log "ERROR: MODE must be xnode or local"; exit 1
fi
sed -e "s/__RX_LIST__/$LIST/" -e "s/__RING__/$RING/g" -e "s/__HOSTMEM__/$HOSTMEM/g" \
    "$HERE/configs/server_256b.template.yml" > "$OUT/server_256b.yml"
cp "$DD" "$OUT/"
log "mode $MODE · receivers: $LIST · ring $RING chunks · RAM pool $HOSTMEM GiB"

# --- processes ---
pids=()
start() {
    local n=$1; shift
    setsid "$@" > "$OUT/$n.log" 2>&1 < /dev/null &
    pids+=($!)
    log "$n pid $!"
}
wait_for() {
    for _ in $(seq "$3"); do grep -q "$2" "$1" 2>/dev/null && return 0; sleep 1; done
    log "TIMEOUT waiting for '$2' in $1"; return 1
}
shutdown() {
    log "shutting down"
    for p in "${pids[@]}"; do kill -INT -- -"$p" 2>/dev/null; done
    for _ in $(seq 60); do pgrep -f "^$PYPIR " > /dev/null || pgrep -f "fetch_mode[l]" >/dev/null || break; sleep 1; done
    for p in "${pids[@]}"; do kill -KILL -- -"$p" 2>/dev/null; done
    kill "${monitors[@]}" 2>/dev/null
    rm -rf /dev/shm/pirate_fetch/fetch
    "$PYPIR" "$HERE/tools/summary.py" "$OUT" > /dev/null 2>&1 && log "summary in $OUT/summary.md"
}
trap shutdown EXIT
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 5 > "$OUT/gpu.csv" &
monitors=($!)
vmstat -t 5 > "$OUT/vmstat.log" &
monitors+=($!)

start fetch_model env LD_LIBRARY_PATH="$(ls -d $SP/nvidia/*/lib 2>/dev/null | tr '\n' ':')${LD_LIBRARY_PATH:-}" \
    "$PYFETCH" "$HERE/fetch/fetch_model.py" --address 127.0.0.1:7650
wait_for "$OUT/fetch_model.log" "fetch_model: ready" 300 || exit 1
start sifter "$PYPIR" "$HERE/sifter/baseband_sifter.py" --listen 127.0.0.1:7500 --out "$OUT" \
    --cut "${CUT:-0.2171}" --dm-max-baseband "${DM_BB:-1000}" --buffer-s "${BUFFER_S:-39.7}"
wait_for "$OUT/sifter.log" "listening" 60 || exit 1
start fetch_stage "$PYPIR" "$HERE/fetch/fetch_stage.py" --listen 127.0.0.1:7600 --sifter 127.0.0.1:7500 \
    --pirate 127.0.0.1:6000 --model 127.0.0.1:7650 --windows "$OUT/windows" --out "$OUT" --snr-min "${SNR_FETCH:-7.5}"
wait_for "$OUT/fetch_stage.log" "listening" 60 || exit 1
start grouper "$PYPIR" "$HERE/grouper/grouper_v2.py" 127.0.0.1:7000 -s 127.0.0.1:7600 -t "${GROUPER_T:-7.5}" \
    --group-mode "${GROUPER_MODE:-v2}" --k-total 1024 --profile --sifter-timeout 10 --out "$OUT/windows" --log-all "$OUT/all_events.log"
sleep 3
start server "$PIRATE" run server "$OUT/server_256b.yml" "$OUT/$(basename "$DD")"
wait_for "$OUT/server.log" "server(s) started" 900 || exit 1
log "server ready"
# when each chunk is fully received and fully processed (splits transport / pirate / grouper in stage_times.py)
start ring_timing "$PYPIR" "$HERE/tools/ring_timing.py" --pirate 127.0.0.1:6000 --nbeams 256 --out "$OUT"

if [ "$MODE" = "local" ]; then
    log "test emitter starting (256 beams: 1 beam with .fil files, 255 with noise; data in $CHARTS_SET_DIR)"
    "$PYPIR" "$CHARTS/07_emitter/emitter.py" --config "${EMITTER_CONFIG:-$HERE/configs/emitter_256b_local.yml}" --out "$OUT" \
        --limit "${LIMIT:-2}" > "$OUT/emitter.out" 2>&1 &
    EMITTER=$!
fi
log "waiting for data and comparing the X-engine metadata with $(basename "$DD")"
"$PYPIR" "$HERE/tools/verify_metadata.py" "$DD" --pirate 127.0.0.1:6000 --wait 900 | tee "$OUT/verify_metadata.txt"
rc=${PIPESTATUS[0]}
if [ "$rc" != 0 ]; then
    log "metadata: different or not received (code $rc); see verify_metadata.txt. Aborting"
    exit 1
fi
log "metadata OK; running $DURATION s"
if [ "$MODE" = "local" ]; then
    timeout "$DURATION" tail --pid=$EMITTER -f /dev/null
    kill $EMITTER 2>/dev/null
    sleep 20
else
    sleep "$DURATION"
fi
log "end of the run"
