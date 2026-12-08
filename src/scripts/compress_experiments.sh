#!/bin/bash
#SBATCH -J comp-exp1
#SBATCH --partition=capella
#SBATCH -A p_nanoparticle
#SBATCH --time=30:00:00            
#SBATCH --partition=capella
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6                                        
#SBATCH --mem-per-cpu=12000                       
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mail-user=l.medrano-sandonas@hzdr.de
#SBATCH --mail-type=ALL
#SBATCH -o /data/horse/ws/leme420g-proj2025/qmdiff/v20261118/Data/archives/logs/compress-%A_%a.out
#SBATCH -e /data/horse/ws/leme420g-proj2025/qmdiff/v20261118/Data/archives/logs/compress-%A_%a.err
#
# Compress the data of finished experiments into one .tar.xz per experiment.
# Each archive contains  Data/<exp>/  and  Experiments/<exp>/  (paths relative
# to the project root), so it unpacks back in place with:
#     tar -xJf Data/archives/<exp>.tar.xz -C /data/horse/ws/leme420g-proj2025/qmdiff/v20261118
#
# Usage
#   SLURM (one array task per experiment in EXPERIMENTS below):
#       mkdir -p Data/archives/logs && sbatch src/scripts/compress_experiments.sh
#   Locally / interactively, for any experiments:
#       bash src/scripts/compress_experiments.sh aqm7x2_0 aqm7x_base_0
#
# Environment overrides
#   XZ_LEVEL=6           xz preset (0-9); higher = smaller but slower / more RAM
#   XZ_THREADS=<n>       default: SLURM_CPUS_PER_TASK, else nproc
#   ARCHIVE_DIR=<dir>    default: <project>/Data/archives
#   DELETE_ORIGINALS=1   remove Data/<exp> and Experiments/<exp> after the
#                        archive has been verified (default: keep them)

set -euo pipefail

PROJECT_ROOT=/data/horse/ws/leme420g-proj2025/qmdiff/v20261118
EXPERIMENTS=(aqm7x2_0)

XZ_LEVEL=${XZ_LEVEL:-6}
XZ_THREADS=${XZ_THREADS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}
ARCHIVE_DIR=${ARCHIVE_DIR:-$PROJECT_ROOT/Data/archives}
DELETE_ORIGINALS=${DELETE_ORIGINALS:-0}

log() { echo "[$(date '+%F %T')] $*"; }

compress_one() {
    local exp=$1
    local out=$ARCHIVE_DIR/$exp.tar.xz
    local tmp=$out.partial
    local paths=()

    [[ -d $PROJECT_ROOT/Data/$exp ]]        && paths+=("Data/$exp")
    [[ -d $PROJECT_ROOT/Experiments/$exp ]] && paths+=("Experiments/$exp")
    if (( ${#paths[@]} == 0 )); then
        log "ERROR [$exp]: neither Data/$exp nor Experiments/$exp exists"; return 1
    fi
    if [[ -e $out ]]; then
        log "ERROR [$exp]: $out already exists; remove it first to recompress"; return 1
    fi

    local n_src
    n_src=$(cd "$PROJECT_ROOT" && find "${paths[@]}" | wc -l)
    log "[$exp] archiving ${paths[*]} ($(cd "$PROJECT_ROOT" && du -sch --apparent-size "${paths[@]}" | tail -1 | cut -f1), $n_src entries)"
    log "[$exp] xz -$XZ_LEVEL with $XZ_THREADS threads -> $out"

    # Write to .partial and rename only on success, so an interrupted run
    # never leaves something that looks like a finished archive.
    tar -cf - -C "$PROJECT_ROOT" "${paths[@]}" \
        | xz -"$XZ_LEVEL" -T"$XZ_THREADS" -c > "$tmp"

    # Verify: decompressing checks the xz CRCs, and the tar listing must
    # contain every file and directory that was on disk.
    log "[$exp] verifying archive"
    local n_tar
    n_tar=$(xz -dc "$tmp" | tar -tf - | wc -l)
    if [[ $n_tar -ne $n_src ]]; then
        log "ERROR [$exp]: archive has $n_tar entries, source has $n_src; keeping $tmp for inspection"
        return 1
    fi

    mv "$tmp" "$out"
    (cd "$ARCHIVE_DIR" && sha256sum "$exp.tar.xz" > "$exp.tar.xz.sha256")
    log "[$exp] done: $(du -h --apparent-size "$out" | cut -f1), $n_tar entries verified, sha256 in $out.sha256"

    if [[ $DELETE_ORIGINALS == 1 ]]; then
        log "[$exp] DELETE_ORIGINALS=1: removing ${paths[*]}"
        (cd "$PROJECT_ROOT" && rm -rf -- "${paths[@]}")
    fi
}

mkdir -p "$ARCHIVE_DIR/logs"

if (( $# > 0 )); then
    todo=("$@")                                        # explicit list
elif [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    todo=("${EXPERIMENTS[$SLURM_ARRAY_TASK_ID]}")      # one per array task
else
    todo=("${EXPERIMENTS[@]}")                         # all, sequentially
fi

status=0
for exp in "${todo[@]}"; do
    compress_one "$exp" || status=1
done
exit $status
