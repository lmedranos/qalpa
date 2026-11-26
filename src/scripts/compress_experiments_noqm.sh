#!/bin/bash
#SBATCH -J comp-noqm1
#SBATCH --partition=capella
#SBATCH -A p_nanoparticle
#SBATCH --time=24:00:00            
#SBATCH --partition=capella
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6                                        
#SBATCH --mem-per-cpu=10000                       
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mail-user=l.medrano-sandonas@hzdr.de
#SBATCH --mail-type=ALL
#SBATCH -o /data/horse/ws/leme420g-proj2025/qmdiff/v20261118/Data/archives/logs/compress-noqm-%j.out
#SBATCH -e /data/horse/ws/leme420g-proj2025/qmdiff/v20261118/Data/archives/logs/compress-noqm-%j.err
#
# Like compress_experiments.sh, but leaves out the per-iteration QM folders
#     Data/<exp>/iter_<N>/prop_calc
#     Data/<exp>/iter_<N>/relaxed
# Everything else of Data/<exp>/ and Experiments/<exp>/ goes into
#     <ARCHIVE_DIR>/<exp>.noqm.tar.xz
# (paths relative to the project root), which unpacks back in place with:
#     tar -xJf Data/archives/<exp>.noqm.tar.xz -C /data/horse/ws/leme420g-proj2025/qmdiff/v20261118
# The list of excluded folders is saved next to it as <exp>.noqm.excluded.txt.
#
# Since the archive is deliberately incomplete, this script never deletes the originals.
#
# Usage
#   SLURM, experiments listed in EXPERIMENTS below (one after the other):
#       mkdir -p Data/archives/logs && sbatch src/scripts/compress_experiments_noqm.sh
#   SLURM or locally, for any experiments:
#       sbatch src/scripts/compress_experiments_noqm.sh aqm7x2_0 aqm7x_base_0
#       bash   src/scripts/compress_experiments_noqm.sh aqm7x2_0
#
# Environment overrides
#   XZ_LEVEL=6           xz preset (0-9); higher = smaller but slower / more RAM
#   XZ_THREADS=<n>       default: SLURM_CPUS_PER_TASK, else nproc
#   ARCHIVE_DIR=<dir>    default: <project>/Data/archives

set -euo pipefail

PROJECT_ROOT=/data/horse/ws/leme420g-proj2025/qmdiff/v20261118
EXPERIMENTS=(aqm7x2_1 aqm7x_base_0 aqm7x_base_1)
EXCLUDE_DIRS='prop_calc|relaxed'            # folder names dropped inside each iter_<N>/

XZ_LEVEL=${XZ_LEVEL:-6}
XZ_THREADS=${XZ_THREADS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}
ARCHIVE_DIR=${ARCHIVE_DIR:-$PROJECT_ROOT/Data/archives}

log() { echo "[$(date '+%F %T')] $*"; }

compress_one() {
    local exp=$1
    local out=$ARCHIVE_DIR/$exp.noqm.tar.xz
    local tmp=$out.partial
    local excl=$ARCHIVE_DIR/$exp.noqm.excluded.txt
    local paths=()

    [[ -d $PROJECT_ROOT/Data/$exp ]]        && paths+=("Data/$exp")
    [[ -d $PROJECT_ROOT/Experiments/$exp ]] && paths+=("Experiments/$exp")
    if (( ${#paths[@]} == 0 )); then
        log "ERROR [$exp]: neither Data/$exp nor Experiments/$exp exists"; return 1
    fi
    if [[ -e $out ]]; then
        log "ERROR [$exp]: $out already exists; remove it first to recompress"; return 1
    fi

    cd "$PROJECT_ROOT"

    # Exact paths of the folders to leave out: only Data/<exp>/iter_<N>/{prop_calc,relaxed}
    find "Data/$exp" -mindepth 2 -maxdepth 2 -type d -regextype posix-extended \
         -regex "Data/$exp/iter_[0-9]+/($EXCLUDE_DIRS)" 2>/dev/null | sort > "$excl" || true
    local n_excl
    n_excl=$(wc -l < "$excl")

    # Entries that should end up in the archive (same pruning as tar's exclusion)
    local n_src
    n_src=$(find "${paths[@]}" -regextype posix-extended \
                 -regex "Data/$exp/iter_[0-9]+/($EXCLUDE_DIRS)" -prune -o -print | wc -l)

    log "[$exp] archiving ${paths[*]} without $n_excl iter_*/{${EXCLUDE_DIRS//|/,}} folders ($n_src entries)"
    if (( n_excl > 0 )); then
        log "[$exp] excluded folders listed in $excl ($(du -sch --apparent-size $(cat "$excl") | tail -1 | cut -f1) left out)"
    fi
    log "[$exp] xz -$XZ_LEVEL with $XZ_THREADS threads -> $out"

    # --anchored --no-wildcards: every line of $excl is an exact path from the project root,
    # so a folder with the same name elsewhere is kept. Written to .partial, renamed on success.
    tar -cf - --anchored --no-wildcards --exclude-from="$excl" "${paths[@]}" \
        | xz -"$XZ_LEVEL" -T"$XZ_THREADS" -c > "$tmp"

    # Verify: decompression checks the xz CRCs; the listing must have exactly the expected
    # entries, and nothing below an excluded folder.
    log "[$exp] verifying archive"
    local listing n_tar n_leak
    listing=$(mktemp)
    xz -dc "$tmp" | tar -tf - > "$listing"
    n_tar=$(wc -l < "$listing")
    n_leak=$(grep -cE "^Data/$exp/iter_[0-9]+/($EXCLUDE_DIRS)(/|$)" "$listing" || true)
    rm -f "$listing"
    if [[ $n_tar -ne $n_src || $n_leak -ne 0 ]]; then
        log "ERROR [$exp]: archive has $n_tar entries (expected $n_src), $n_leak from excluded folders; keeping $tmp for inspection"
        return 1
    fi

    mv "$tmp" "$out"
    (cd "$ARCHIVE_DIR" && sha256sum "$(basename "$out")" > "$(basename "$out").sha256")
    log "[$exp] done: $(du -h --apparent-size "$out" | cut -f1), $n_tar entries verified, sha256 in $out.sha256"
}

mkdir -p "$ARCHIVE_DIR/logs"

if (( $# > 0 )); then
    todo=("$@")
else
    todo=("${EXPERIMENTS[@]}")
fi

status=0
for exp in "${todo[@]}"; do
    compress_one "$exp" || status=1
done
exit $status
