#!/usr/bin/env bash
# rocr-fix.sh: builds the ROCm runtime fixes Avalon needs on RDNA2 (gfx103x) into a directory of its own.
# The system ROCm is not changed: Avalon loads the files through LD_LIBRARY_PATH.
#
#   scripts/rocr-fix.sh [OUT_DIR]        (default: rocr-fix/ next to scripts/)
#
# What it makes:
#   libhsa-runtime64.so.1  a copy of the system's ROCr with one jump changed at each place where
#                          BlitSdma::PendingBytes() checks its ring index: the index can be one slot past the end
#                          (SDMA read pointer 4 bytes before the ring's end) and the library aborts the process
#                          (stl_vector.h assertion) under the MoE cache's many SDMA copies. Changed, that case
#                          returns 0. Found in hsa-rocr 7.2.4 (2 places), 10.1 and 10.2 (3 places).
#                          The same fix in source: scripts/rocr-pendingbytes.patch (rocm-systems develop) and
#                          scripts/rocr-pendingbytes-rocm-7.2.4.patch, for a ROCr built from source.
#   librocsolver.so.0      a stub: hipBLAS links rocSOLVER, Avalon never calls it, and with
#                          HIP_ENABLE_DEFERRED_LOADING=0 the ROCm 10.x library aborts at start.
#                          ROCSOLVER_STUB=0 skips it.
# Run it again after every update of ROCm.
#
# Settings: ROCM_PATH (default /opt/rocm).

set -euo pipefail

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-$HERE/../rocr-fix}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

die() { echo "rocr-fix: $*" >&2; exit 1; }

command -v python3 >/dev/null || die "python3 is needed"

# --- ROCr: PendingBytes -----------------------------------------------------------------------------------------
HSA="$ROCM_PATH/lib/libhsa-runtime64.so.1"
[ -e "$HSA" ] || die "$HSA not found (set ROCM_PATH)"
HSA="$(readlink -f "$HSA")"

# not fatal: without the copy, the rocSOLVER stub below is still made
if ! python3 - "$HSA" "$OUT/libhsa-runtime64.so.1" <<'EOF'
import os, sys
src, dst = sys.argv[1], sys.argv[2]
data = bytearray(open(src, 'rb').read())
# cmp rcx,rdx; jae +0x10 (to the assertion); sub rax,[rsi+rcx*8]; ret; nopl (8 bytes); xor eax,eax; ret
# the jump's target becomes +0x0d: the "xor eax,eax; ret" right before the assertion
orig    = bytes.fromhex('4839d17310482b04cec30f1f8400000000' '0031c0c3')
patched = bytes.fromhex('4839d1730d482b04cec30f1f8400000000' '0031c0c3')
hits, i = [], data.find(orig)
while i >= 0:
    hits.append(i)
    i = data.find(orig, i + 1)
done = data.count(patched)
if not hits:
    if done:
        sys.exit('rocr-fix: %s is already patched (%d places)' % (src, done))
    sys.exit('rocr-fix: the PendingBytes check was not found in %s: this ROCr was built differently or is fixed; '
             'nothing written, run Avalon without the copy and report it if it aborts in stl_vector.h' % src)
if len(hits) > 4:
    sys.exit('rocr-fix: %d places matched in %s, more than expected; nothing written' % (len(hits), src))
for h in hits:
    data[h + 4] = 0x0d
tmp = dst + '.tmp'
open(tmp, 'wb').write(data)
os.chmod(tmp, 0o755)
os.replace(tmp, dst)   # a running process keeps the old file
print('rocr-fix: %s -> %s, %d places (file offsets %s)' % (src, dst, len(hits), ', '.join(hex(h + 4) for h in hits)))
EOF
then
    echo "rocr-fix: no ROCr copy made, going on with the rocSOLVER stub" >&2
fi

# --- rocSOLVER stub ---------------------------------------------------------------------------------------------
if [ "${ROCSOLVER_STUB:-1}" != 0 ]; then
    HIPBLAS="$ROCM_PATH/lib/libhipblas.so"
    if [ -e "$HIPBLAS" ]; then
        SYMS="$(nm -D --undefined-only "$HIPBLAS" | awk '$2 ~ /^rocsolver_/ {print $2}')"
        if [ -n "$SYMS" ]; then
            command -v cc >/dev/null || die "a C compiler (cc) is needed for the rocSOLVER stub (or ROCSOLVER_STUB=0)"
            STUB_C="$(mktemp --suffix=.c)"
            trap 'rm -f "$STUB_C"' EXIT
            echo "/* rocSOLVER stub made by Avalon's scripts/rocr-fix.sh: hipBLAS links these, Avalon never calls them */" > "$STUB_C"
            for s in $SYMS; do
                echo "int $s(void) { return 1; }" >> "$STUB_C"
            done
            cc -shared -fPIC -O1 -Wl,-soname,librocsolver.so.0 -o "$OUT/librocsolver.so.0.tmp" "$STUB_C"
            mv -f "$OUT/librocsolver.so.0.tmp" "$OUT/librocsolver.so.0"
            echo "rocr-fix: rocSOLVER stub with $(echo "$SYMS" | wc -l) symbols -> $OUT/librocsolver.so.0"
        fi
    fi
fi

# --- CachyOS: libamdhip64 ---------------------------------------------------------------------------------------
if grep -qi '^ID=cachyos' /etc/os-release 2>/dev/null && [ ! -e "$OUT/libamdhip64.so.7" ]; then
    cat <<'EOF'
rocr-fix: CachyOS: its x86_64_v3 build of hip-runtime-amd crashes on gfx1030 in the first hipMemset. Put the generic
  Arch build next to the other files: download hip-runtime-amd (same version) from the Arch "extra" repository,
  check its signature, and copy its opt/rocm/lib/libamdhip64.so.7* into this directory (keep the symlink).
EOF
fi

cat <<EOF

Run Avalon with:
  LD_LIBRARY_PATH=$OUT HIP_ENABLE_DEFERRED_LOADING=0 GPU_MAX_HW_QUEUES=2 HSA_ENABLE_SDMA=1 llama-server ...
EOF
