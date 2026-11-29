# Running the Mini-Project 2 pipeline on USC CARC (Discovery)

The CARC route is the course's intended setup (see `HPC-Instructions.md`): the CARLA 0.9.15
server runs from the course's Singularity image, Python runs in the `carla-mp2` conda
environment outside of it, and a Slurm GPU allocation supplies the GPU.

`hpc/run_pipeline.sh` does the same as the Colab notebook: it trains both models, runs all
scenarios `NUM_RUNS` times, evaluates them with `mp2_evaluation`, and then writes the
summary, plots, plant calibration, H.264 videos and the submission folder. You can run it
interactively (`salloc`) or as a batch job (`sbatch hpc/mp2.sbatch`), which keeps running
after you log out.

Conventions: lines starting with `$` are commands (copy the text after `$`). `<netid>` is
your USC NetID.

---

## 0. Connect

Connect to USC Secure Wireless or the USC VPN, then either:

```shell
$ ssh <netid>@discovery.usc.edu
```

or use OnDemand (https://ondemand.carc.usc.edu → Clusters → Discovery Shell Access).

---

## 1. One-time setup (login node)

### 1.1 conda environment (Python 3.10)

Skip this if `~/.conda/envs/carla-mp2` already exists.

```shell
$ module purge
$ module load conda
$ conda init bash
$ conda config --set auto_activate_base false
$ source ~/.bashrc
$ conda create -p ~/.conda/envs/carla-mp2 python=3.10 -c conda-forge -y
$ conda activate ~/.conda/envs/carla-mp2
$ which python          # must print ~/.conda/envs/carla-mp2/bin/python
```

Optional: `ffmpeg` gives browser-playable H.264 copies of the videos. Without it the pipeline
skips that step, and you play `vids/*.mp4` in VLC.

```shell
$ conda install -y -c conda-forge ffmpeg
```

### 1.2 Get the code into your home directory

**Option A: clone from GitHub** (after you pushed the repo). For a private repository, use a
GitHub personal access token as the password, or an SSH key added to GitHub.

```shell
$ cd ~
$ git clone https://github.com/<your-github-user>/csci513-miniproject2.git
```

To update it later:

```shell
$ cd ~/csci513-miniproject2 && git pull
```

**Option B: copy from your laptop.** Run this in a terminal on your own machine (Windows
PowerShell works too), not on Discovery:

```shell
$ scp -r "<path-to>/csci513-miniproject2" <netid>@discovery.usc.edu:~/
```

### 1.3 YOLOv3 weights and Python packages

```shell
$ cd ~/csci513-miniproject2
$ cp /project2/jdeshmuk_786/yolo.h5 mp2_distance_predictor/yolo.h5
$ conda activate ~/.conda/envs/carla-mp2
$ python3 -m pip install -U -e .      # TensorFlow etc.; takes a few minutes
```

---

## 2a. Run interactively (salloc)

Ask for 3 hours. Three runs of 15 scenarios plus training take about 1-1.5 h, and the
allocation is killed at the time limit.

```shell
$ salloc --time=3:00:00 --cpus-per-task=8 --mem=32GB --account=jdeshmuk_786 --partition=gpu --gres=gpu:1
$ nvidia-smi
$ module load apptainer
$ module load cuda
$ module load cudnn
$ export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
$ source ~/.bashrc
$ conda activate ~/.conda/envs/carla-mp2
$ cd ~/csci513-miniproject2
$ bash hpc/run_pipeline.sh
```

You don't need to start CARLA yourself: the script starts it before each run, waits for it,
pre-loads `Town06`, and stops it at the end. It uses a port derived from the job id, so it
does not collide with another CARLA on a shared node.

Useful variants:

```shell
# quick check: one run, stop-and-go scenarios only
$ NUM_RUNS=1 SCENARIOS='test_data/scenario3_*.json' bash hpc/run_pipeline.sh

# reuse the models you already trained
$ RETRAIN=0 bash hpc/run_pipeline.sh

# try other controller constants without editing the file (not used by the grader)
$ MP2_CONTROLLER_PARAMS='{"EGO_DECEL": 4.5}' RETRAIN=0 bash hpc/run_pipeline.sh
```

Manual equivalent of what the script runs, following the README (CARLA on port 2000):

```shell
$ singularity exec --nv /project2/jdeshmuk_786/carla-0.9.15_4.11.sif bash /home/carla/CarlaUE4.sh -nosound -vulkan -RenderOffScreen &
# wait ~30-60 s for CARLA to load
$ cd mp2_distance_predictor && python3 train_in_lane_model.py && python3 train_distance_model.py && cd ..
$ python3 -m mp2_simulator test_data/*        # -> logs/, vids/
$ python3 -m mp2_evaluation logs/*
```

---

## 2b. Run as a batch job (recommended for full runs)

```shell
$ cd ~/csci513-miniproject2
$ sbatch hpc/mp2.sbatch
# Submitted batch job <jobid>

$ squeue --me                          # PD = waiting for a GPU, R = running
$ tail -f slurm-mp2-<jobid>.out        # live log (Ctrl+C stops watching, not the job)
$ scancel <jobid>                      # cancel if needed
```

Override settings at submit time:

```shell
$ sbatch --export=ALL,NUM_RUNS=1,SCENARIOS='test_data/scenario3_*.json' hpc/mp2.sbatch
$ sbatch --export=ALL,RETRAIN=0,MP2_CONTROLLER_PARAMS='{"EGO_DECEL": 4.5}' hpc/mp2.sbatch
```

---

## 3. Results

Everything goes to `~/csci513-miniproject2/runs/<date>_carc_<jobid>/`:

```
config.json                  git commit, settings, controller overrides
carla_server.log
models/                      trained .h5 files + training plots/metrics
run1/ run2/ run3/
   logs/                     graded traces (CSV)
   vids/  vids_h264/         camera videos (raw mp4v / browser-playable)
   estimates/                per step: YOLO box, lane probability, estimate, tracker, command, mode
   evaluation.txt            output of python -m mp2_evaluation
   errors/                   tracebacks of crashed scenarios (if any)
summary/
   summary.md                grade per run, failures, scenarios that flip, plant, perception
   results.csv  calibration.json  perception.json
   plots/                    heatmaps, perception scatter, one figure per episode
submission/                  the 5 files to upload to Brightspace
```

Read the summary on Discovery:

```shell
$ cat ~/csci513-miniproject2/runs/*/summary/summary.md | less
```

After the first run, check `summary/calibration.json`. Compare
`ego_decel_at_full_brake_cmd` with `EGO_DECEL`, and `lead_max_decel_p1` with `LEAD_DECEL`, in
`mp2_controller/controller.py`.

---

## 4. Copy results to your USC Google Drive (rclone)

One-time setup. If `module load rclone` fails, install a personal copy:
`mkdir -p ~/bin && cd ~/bin && curl -sSLO https://downloads.rclone.org/rclone-current-linux-amd64.zip && unzip -jo rclone-current-linux-amd64.zip '*/rclone' && cd ~`,
then use `~/bin/rclone`.

```shell
$ module load rclone
$ rclone config
#  n (new remote) -> name: uscdrive -> storage: drive -> client_id/secret: leave empty
#  scope: 1 (full access) -> service_account_file: leave empty -> advanced config: n
#  "Use web browser to automatically authenticate?" -> n
#  It prints:  rclone authorize "drive" "<...>"
#  Run that command on your laptop (rclone installed there), sign in with your USC
#  Google account, and paste the token it prints back into Discovery.
#  shared drive: n -> confirm: y -> quit: q
```

Then, after each pipeline run:

```shell
$ cd ~/csci513-miniproject2
$ rclone copy runs/<run-id> uscdrive:CSCI513_MP2/runs/<run-id> -P
# or everything at once:
$ rclone copy runs uscdrive:CSCI513_MP2/runs -P
```

If USC's Google Workspace blocks rclone sign-in, use one of the options in section 5.

---

## 5. Download to your laptop instead

Run on **your own machine**:

```shell
# the five submission files
$ scp "<netid>@discovery.usc.edu:csci513-miniproject2/runs/<run-id>/submission/*" .

# a whole run folder (logs, videos, plots)
$ scp -r <netid>@discovery.usc.edu:csci513-miniproject2/runs/<run-id> .
```

Or OnDemand → Files → Home Directory → `csci513-miniproject2/runs/...` → Download.

---

## 6. Other useful commands

```shell
# controller sanity check without CARLA (no GPU allocation needed; ~1 min)
$ python tools/offline_sim.py --seeds 5

# re-summarise existing runs (e.g. after editing summarize.py)
$ python tools/summarize.py --runs runs/<run-id>/run* --out runs/<run-id>/summary

# README load check on the exact files you submit
$ python3 -c "from keras.models import load_model; load_model('mp2_distance_predictor/distance_model.h5')"

$ myquota                               # home directory space
```

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `CARLA did not come up within 5 minutes` | Read `runs/<run-id>/carla_server.log`. Check that `nvidia-smi` works and `module load apptainer` was run. Resubmit if the node was bad. |
| `time-out of 10000ms while waiting for the simulator` | Use `hpc/run_pipeline.sh` or `tools/run_sim.py`: they pre-load Town06 and raise the client timeout. |
| Port already in use / connects to someone else's CARLA | The script picks a port from the job id; force another with `CARLA_PORT=2600 bash hpc/run_pipeline.sh`. |
| TF prints `GPUs: []` (YOLO on CPU, much slower) | Try `pip install "tensorflow[and-cuda]==2.16.1"` in the env. The script then adds pip's CUDA libraries to `LD_LIBRARY_PATH` automatically. |
| `$'\r': command not found` | The scripts got Windows line endings: `sed -i 's/\r$//' hpc/*.sh hpc/*.sbatch` |
| Job killed at the time limit | Use a larger `--time` (sbatch: edit `#SBATCH --time`) or fewer runs (`NUM_RUNS=1`). |
| `Could not deserialize 'keras.metrics.mse'` | The model was compiled with `'mse'`; the training scripts here use `'mean_squared_error'`. Retrain. |

---

## 8. Release the GPU when done

```shell
$ exit             # leaves the salloc shell -> "Relinquishing job allocation"
$ squeue --me      # should be empty
$ scancel <jobid>  # only if something is still listed
```

Keep the project in your home directory. Do not copy code or models into
`/project2/jdeshmuk_786/`, which every student in the class can read.
