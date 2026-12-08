#!/bin/bash
# Lensed SN Ia population at scale: per shard, simulate N_PER_SHARD SLSim lens systems (seed = shard),
# then keep every system's metadata and, for systems whose brightest image has a near-peak visit
# (+-5 rest-frame days) at S/N >= 5, the science/template/difference stamps of that image's
# near-peak visit in each band. ~40 min and ~2.7 GB per shard; ~17.6% of systems pass.
#
#   sbatch --array=0-3 simulations/scripts/submit_peak_stamps.sh        # one shard per task (pilot)
#   # The account runs at most 40 jobs at once, so pack shards: task t runs shards
#   # FIRST + t*K ... FIRST + t*K + K-1 in parallel, one CPU each.
#   sbatch --array=0-51 --cpus-per-task=16 --mem=64G --export=ALL,SHARDS_PER_TASK=16,FIRST_SHARD=44 simulations/scripts/submit_peak_stamps.sh
#
# Unlensed: --export=ALL,SIM_CLASS=snia_bayesn_volumetric,N_PER_SHARD=5000,SEED_OFFSET=1000000,...
# Alert selection on existing shards (light curves kept, so no new simulation): add MODE=alert.
# Other galaxy light profiles on existing shards (imaging only): add PROFILE=bulge_disk|clumpy|real|mix;
# outputs get a _<profile> suffix (alert_metadata_real.parquet), beside the Sersic ones.
#
# Output: simulations/results/<class>_peak/shard_NNNN/{lightcurves.pkl, metadata.parquet, peak_stamps.npz}.
# global_system_id = shard * N_PER_SHARD + system id. A shard with metadata.parquet is done and is
# skipped, so resubmitting the same array resumes.
#
#SBATCH --job-name=lsn_peak
#SBATCH --partition=caps
#SBATCH --account=caps
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/lsn_peak_%A_%a.log

CLASS=${SIM_CLASS:-lensed_snia_slsim}   # or snia_bayesn_volumetric (unlensed)
N_PER_SHARD=${N_PER_SHARD:-2000}
SEED_OFFSET=${SEED_OFFSET:-0}          # seed = shard + SEED_OFFSET (keep classes on separate seeds)
MODE=${MODE:-peak}                     # peak (near-peak S/N cut) or alert (first difference-image detection)
PROFILE=${PROFILE:-}                   # galaxy light profile override (run_images.py --galaxy-profile)
SUPERSAMPLE=${SUPERSAMPLE:-}           # compact-galaxy supersampling override (run_images.py --compact-supersample)
REDO_TAG=${REDO_TAG:-}                 # re-image shards that are already done (overwriting their files); a shard
                                       # counts as redone once $DONE_FILE.$REDO_TAG exists (e.g. REDO_TAG=supersample8)
DONE_FILE=$([ "$MODE" = alert ] && echo alert_metadata || echo metadata)${PROFILE:+_$PROFILE}.parquet
K=${SHARDS_PER_TASK:-1}
FIRST=${FIRST_SHARD:-0}
LAST=${LAST_SHARD:-999999}
ENV_DIR=${ENV_DIR:-/projects/ncsa/caps/aadyaa2/conda/envs/jolteon}  # conda env prefix; override to relocate

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

run_shard() {
    local shard=$1 out
    out=simulations/results/${CLASS}_peak/$(printf "shard_%04d" "$shard")
    if [ -n "$REDO_TAG" ]; then
        if [ -f "$out/$DONE_FILE.$REDO_TAG" ]; then echo "$out redone; skipping"; return 0; fi
    elif [ -f "$out/$DONE_FILE" ]; then echo "$out done; skipping"; return 0; fi
    if [ ! -f "$out/lightcurves.pkl" ]; then
        "${ENV_DIR}/bin/python" run_sim.py "$CLASS" --n-samples "$N_PER_SHARD" --seed $((shard + SEED_OFFSET)) --out "$out" || return 1
    fi
    "${ENV_DIR}/bin/python" run_images.py "$CLASS" --mode "$MODE" --results-dir "$out" \
        --half-window 5 --min-snr 5 --other-band-days 5 --id-offset $((shard * N_PER_SHARD)) ${PROFILE:+--galaxy-profile $PROFILE} ${SUPERSAMPLE:+--compact-supersample $SUPERSAMPLE} \
        && { [ -z "$REDO_TAG" ] || touch "$out/$DONE_FILE.$REDO_TAG"; }
}

pids=()
for ((i = 0; i < K; i++)); do
    shard=$((FIRST + SLURM_ARRAY_TASK_ID * K + i))
    [ "$shard" -gt "$LAST" ] && break
    if [ "$K" -eq 1 ]; then
        run_shard "$shard" &
    else
        run_shard "$shard" > "logs/lsn_peak_${SLURM_ARRAY_JOB_ID}_shard$(printf %04d "$shard").log" 2>&1 &
    fi
    pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit $status
