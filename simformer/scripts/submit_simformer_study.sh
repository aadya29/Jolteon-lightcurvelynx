#!/bin/bash
# Simformer architecture study: {dense, structured attention} x {cnn, vit, resnet encoder}, trained on
# the lensed + unlensed peak-stamp datasets, then compared.
#
#   simformer/scripts/submit_simformer_study.sh [AFTER_JOB_IDS]     # e.g. 12751364:12751575 (simulation arrays)
#
# Options (environment): OUT, SELECTION (peak | alert), VARIANTS (space-separated tag:encoder:attention[:extra],
# extra = notemplate (difference stamps only), balance (equal N = 1 / 2 / >=3 batches) or train flags joined by commas,
# e.g. --lr=1e-3,--compile,--ema=0.999), STEPS, GPU, GPU_FEATURES (e.g. "h200|rtx6000b|H100" with GPU=gpu:1), MEM, CMP_NAME (table name; default compare.md), CMP_TAGS (more tags in it),
# REUSE_DATA=1 (train on the existing $OUT/data.npz instead of re-preparing it), PROFILE (galaxy-profile
# shard files, run_images.py --galaxy-profile), DATA (cache path; default $OUT/data.npz), SHARDS (prepare roots; default
# the SN Ia lensed + unlensed shards; add simulations/results/cc_alerts/<class>_peak for CC), N_TEST / N_VAL (held-out tail). E.g. the alert-selection retrain and its template-free shortcut check:
#   OUT=simformer/results/alert SELECTION=alert GPU=gpu:RTX6000B:1 MEM=192G \
#   VARIANTS="dense_resnet:resnet:dense dense_resnet_diffonly:resnet:dense:notemplate" simformer/scripts/submit_simformer_study.sh 12880183
#
# Chain: prepare (CPU; after AFTER_JOB_IDS finish) -> 6 variants (one L40S GPU each: train, evaluate)
# -> compare. Outputs in simformer/results/study/<variant>/ and simformer/results/study/compare.md.
# Every variant trains the same number of steps (STEPS) on the same data and test split.
set -e
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
OUT=${OUT:-simformer/results/study}
DATA=${DATA:-$OUT/data.npz}
PROFILE=${PROFILE:-}
SELECTION=${SELECTION:-peak}
SHARDS=${SHARDS:-"simulations/results/lensed_snia_slsim_peak simulations/results/snia_bayesn_volumetric_peak"}
N_TEST=${N_TEST:-10000}
N_VAL=${N_VAL:-5000}
STEPS=${STEPS:-120000}
GPU=${GPU:-gpu:L40S:1}
MEM=${MEM:-96G}
VARIANTS=${VARIANTS:-"dense_cnn:cnn:dense structured_cnn:cnn:structured dense_vit:vit:dense structured_vit:vit:structured dense_resnet:resnet:dense structured_resnet:resnet:structured"}
mkdir -p $OUT logs

dep=${1:+--dependency=${DEP_TYPE:-afterany}:$1}  # DEP_TYPE=afterok: prepare only if those jobs succeeded
if [ "${REUSE_DATA:-0}" = 1 ] && [ -f "$DATA" ]; then
    prep=$(sbatch --parsable $dep -J sf_prepare -A campusclusterusers -p caps -c 1 --mem=1G -t 00:05:00 -o /dev/null --wrap true)
    echo "reusing $DATA (placeholder job $prep)"
else
prep=$(sbatch --parsable $dep -J sf_prepare -A campusclusterusers -p caps -c 32 --mem=${PREP_MEM:-200G} -t 03:00:00 \
    -o logs/sf_prepare_%j.log --wrap "cd $PWD; export OMP_NUM_THREADS=1; $PY simformer/scripts/train_simformer.py prepare \
    --shards $SHARDS --selection $SELECTION --workers 32 --out $DATA ${PROFILE:+--profile $PROFILE}")
echo "prepare: $prep"
fi

ids=()
tags=()
for v in $VARIANTS; do
    IFS=: read -r tag enc att extra <<< "$v"
    case "$extra" in notemplate) flags=--no-template ;; balance) flags=--balance ;; --*) flags=${extra//,/ } ;; *) flags= ;; esac
    tags+=("$tag")
    j=$(sbatch --parsable --dependency=afterok:$prep -J sf_$tag -A campusclusterusers -p scavenger --gres=$GPU ${GPU_FEATURES:+--constraint=$GPU_FEATURES} -c 8 \
        --mem=$MEM -t 1-00:00:00 -o logs/sf_${tag}_%j.log --wrap "cd $PWD; export OMP_NUM_THREADS=8; nvidia-smi -L; \
        $PY simformer/scripts/train_simformer.py train --data $DATA --out $OUT --tag $tag --encoder $enc --attention $att $flags \
            --max-steps $STEPS --minutes 1200 --batch 512 --n-test $N_TEST --n-val $N_VAL && \
        $PY simformer/scripts/train_simformer.py evaluate --data $DATA --out $OUT --tag $tag --n-posterior 500 --n-samples 500")
    echo "$tag: $j"
    ids+=("$j")
done

cmp=$(sbatch --parsable --dependency=afterany:$(IFS=:; echo "${ids[*]}") -J sf_compare -A campusclusterusers -p caps -c 2 \
    --mem=8G -t 00:20:00 -o logs/sf_compare_%j.log --wrap "cd $PWD; $PY simformer/scripts/train_simformer.py compare --out $OUT \
    --tags ${CMP_TAGS:-} ${tags[*]} --name ${CMP_NAME:-compare.md}")
echo "compare: $cmp"
