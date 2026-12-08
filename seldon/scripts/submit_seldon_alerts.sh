#!/bin/bash
# Alert light curves for SELDON, per population: (1) extend_alert_baseline.py adds real OpSim visits before
# the first simulated point (BASELINE observed days), (2) seldon_alert_lightcurves.py truncates at the k-th
# detection and writes seldon/results/alerts/<pop>_b<BASELINE>_sAAAA-BBBB_kKK.parquet.
#   seldon/scripts/submit_seldon_alerts.sh                       # defaults below
#   N_IA=20 N_CC_UNLENSED=100 N_CC_LENSED=300 BASELINE=365 OUT=seldon/results/alerts seldon/scripts/submit_seldon_alerts.sh
# Shard counts differ because CC alert rates are low (unlensed ~1.6%, lensed ~0.8% vs ~17% / ~27% for Ia).
set -e
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}  # an env with jolteon + lightcurvelynx (+ torch, hyrax_seldon for the probes)
BASELINE=${BASELINE:-365}
OUT=${OUT:-seldon/results/alerts}
declare -A N=([snia_bayesn_volumetric_peak]=${N_IA:-20} [lensed_snia_slsim_peak]=${N_IA:-20}
              [sn_cc_v19_volumetric_peak]=${N_CC_UNLENSED:-100} [lensed_cc_slsim_peak]=${N_CC_LENSED:-300})
for POP in "${!N[@]}"; do
  S="\$(seq -s ' ' 0 $((${N[$POP]}-1)))"
  EXT=$(sbatch --parsable -J ext_$POP -p secondary -n 1 -c 4 --mem 64G -t 04:00:00 -o logs/ext_${POP}_%j.log \
    --wrap "$PY seldon/scripts/extend_alert_baseline.py --pop $POP --shards $S --baseline $BASELINE")
  sbatch -J seldon_lc_$POP -p secondary -n 1 -c 4 --mem 48G -t 04:00:00 --dependency=afterok:$EXT \
    -o logs/seldon_lc_${POP}_%j.log \
    --wrap "$PY seldon/scripts/seldon_alert_lightcurves.py --pop $POP --shards $S --baseline-days $BASELINE --out $OUT"
done
