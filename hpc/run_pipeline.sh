#!/bin/bash
# Runs everything on a CARC GPU node: train models -> run scenarios in CARLA -> evaluate
# -> summary/plots -> submission folder.
# Run from the project root after salloc (or with sbatch hpc/mp2.sbatch).
#
# options: NUM_RUNS=3  SCENARIOS="test_data/*.json"  RETRAIN=1  CARLA_PORT=...
#          MP2_CONTROLLER_PARAMS='{"EGO_DECEL": 4.5}'  (testing only)
set -eo pipefail

cd "$(dirname "$0")/.."
PROJECT_ROOT=$(pwd)

NUM_RUNS=${NUM_RUNS:-3}
SCENARIOS=${SCENARIOS:-test_data/*.json}
RETRAIN=${RETRAIN:-1}
CARLA_SIF=${CARLA_SIF:-/project2/jdeshmuk_786/carla-0.9.15_4.11.sif}
# pick a port from the job id so we don't clash with someone else's CARLA on the same node
CARLA_PORT=${CARLA_PORT:-$((2000 + (${SLURM_JOB_ID:-0} % 1000) * 3))}

RUN_ID=$(date +%Y%m%d-%H%M%S)_carc${SLURM_JOB_ID:+_$SLURM_JOB_ID}
OUT="$PROJECT_ROOT/runs/$RUN_ID"
mkdir -p "$OUT"

export MPLBACKEND=Agg
export TF_FORCE_GPU_ALLOW_GROWTH=true   # so TF doesn't take all GPU memory from CARLA
export TF_CPP_MIN_LOG_LEVEL=2
export PYTHONUNBUFFERED=1
# needed if tensorflow[and-cuda] was installed with pip
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
for d in "$SITE"/nvidia/*/lib; do
    [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done

echo "== run id:   $RUN_ID"
echo "== output:   $OUT"
echo "== python:   $(command -v python) ($(python --version 2>&1))"
echo "== CARLA:    $CARLA_SIF on port $CARLA_PORT"
echo "== commit:   $(git rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import tensorflow as tf; print('== TF', tf.__version__, 'GPUs:', tf.config.list_physical_devices('GPU'))"

[ -f mp2_distance_predictor/yolo.h5 ] || {
    echo "missing mp2_distance_predictor/yolo.h5:"
    echo "  cp /project2/jdeshmuk_786/yolo.h5 mp2_distance_predictor/yolo.h5"
    exit 1
}

cat > "$OUT/config.json" <<EOF
{"run_id": "$RUN_ID", "git_commit": "$(git rev-parse --short HEAD 2>/dev/null)",
 "num_runs": $NUM_RUNS, "scenarios": "$SCENARIOS", "retrain": $RETRAIN,
 "carla_port": $CARLA_PORT, "controller_overrides": ${MP2_CONTROLLER_PARAMS:-null}}
EOF

# ---------- CARLA ----------
start_carla() {
    stop_carla
    singularity exec --nv "$CARLA_SIF" bash /home/carla/CarlaUE4.sh \
        -nosound -vulkan -RenderOffScreen -carla-rpc-port="$CARLA_PORT" \
        >> "$OUT/carla_server.log" 2>&1 &
    # wait until CARLA is up and load Town06 once (takes a while the first time)
    python - "$CARLA_PORT" <<'PYEOF'
import sys, time
import carla
port = int(sys.argv[1])
for _ in range(60):
    try:
        client = carla.Client("127.0.0.1", port)
        client.set_timeout(10.0)
        version = client.get_server_version()
        break
    except RuntimeError:
        time.sleep(5)
else:
    sys.exit("CARLA did not come up within 5 minutes (see carla_server.log)")
client.set_timeout(600.0)
client.load_world("Town06")
print(f"== CARLA {version} up on port {port}, Town06 loaded", flush=True)
PYEOF
}

stop_carla() {
    pkill -u "$USER" -f "CarlaUE4.*carla-rpc-port=$CARLA_PORT" 2>/dev/null || true
    sleep 5
}
trap stop_carla EXIT

# ---------- train models ----------
if [ "$RETRAIN" = "1" ] || [ ! -f mp2_distance_predictor/in_lane_model.h5 ] \
        || [ ! -f mp2_distance_predictor/distance_model.h5 ]; then
    echo "== training models"
    (cd mp2_distance_predictor && python train_in_lane_model.py 2>&1 | grep -v '^Epoch')
    (cd mp2_distance_predictor && python train_distance_model.py 2>&1 | grep -v '^Epoch')
fi
for m in in_lane_model.h5 distance_model.h5; do   # load check from the README
    python -c "from keras.models import load_model; load_model('mp2_distance_predictor/$m'); print('== loads OK: $m')"
done
mkdir -p "$OUT/models"
cp mp2_distance_predictor/in_lane_model.h5 mp2_distance_predictor/distance_model.h5 "$OUT/models/"
[ -d mp2_distance_predictor/training_logs ] && cp -r mp2_distance_predictor/training_logs "$OUT/models/"

# ---------- simulations ----------
for i in $(seq 1 "$NUM_RUNS"); do
    echo "==================== run $i/$NUM_RUNS ===================="
    start_carla
    SECONDS=0
    # no quotes around $SCENARIOS so the * gets expanded
    python tools/run_sim.py $SCENARIOS --out-dir "$OUT/run$i" --port "$CARLA_PORT" || true
    (cd "$OUT/run$i" && python -m mp2_evaluation logs/*.csv 2>&1 | tee evaluation.txt | tail -n 7) || true
    echo "== run $i took $((SECONDS / 60)) min"
    stop_carla
done

# ---------- summary, videos, submission ----------
python tools/summarize.py --runs "$OUT"/run* --out "$OUT/summary" --scenarios "$SCENARIOS" \
    | sed -n '/Grade per run/,/Closest to failing/p'

if command -v ffmpeg > /dev/null; then
    for src in "$OUT"/run*/vids/*.mp4; do
        dst=${src/\/vids\//\/vids_h264\/}
        mkdir -p "$(dirname "$dst")"
        ffmpeg -loglevel error -y -i "$src" -c:v libx264 -pix_fmt yuv420p -crf 26 \
            -movflags +faststart "$dst" || true
    done
else
    echo "== ffmpeg not found: skipping H.264 conversion (play vids/ in VLC)"
fi

mkdir -p "$OUT/submission"
cp mp2_controller/controller.py \
   mp2_distance_predictor/in_lane_model.h5 mp2_distance_predictor/distance_model.h5 \
   mp2_distance_predictor/train_in_lane_model.py mp2_distance_predictor/train_distance_model.py \
   "$OUT/submission/"
[ -n "${MP2_CONTROLLER_PARAMS:-}" ] && echo "== NOTE: runs used MP2_CONTROLLER_PARAMS=$MP2_CONTROLLER_PARAMS; the submitted controller.py uses its own defaults."

echo "== done: $OUT"
echo "   summary:    $OUT/summary/summary.md"
echo "   submission: $OUT/submission/"
