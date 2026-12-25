#!/bin/bash
# One test process at a time for everybody who works on the engine on one computer, first come, first served; stops a command after 480 s.
# Call: bash <path>/one.sh <command ...>, in the folder where the command belongs. ONE_DIR: the shared queue folder (default: motion-one in TMPDIR).
# Needs: bash and GNU tools. Sets OMP_NUM_THREADS=1 and, unless already set, RUYI_TOOLBOX_HOME to ONE_DIR/registry.
[ $# -ge 1 ] || { echo "usage: bash one.sh <command ...>"; exit 2; }
D=${ONE_DIR:-${TMPDIR:-/tmp}/motion-one}; L=$D/one.lock; Q=$D/queue; mkdir -p $Q
T=$Q/$(date +%s%N)-$$; : > "$T"
trap 'rm -f "$T"' EXIT
while :; do
  touch "$T"
  # A ticket that nobody touches any more belongs to a call that was stopped. So does a lock after ten minutes.
  find $Q -type f -mmin +1 -delete 2>/dev/null
  first=$(ls $Q | sort | head -1)
  if [ "$first" = "$(basename "$T")" ]; then
    [ -n "$(find $L -maxdepth 0 -mmin +10 2>/dev/null)" ] && rmdir $L 2>/dev/null
    mkdir $L 2>/dev/null && break
    sleep .5
  else
    sleep 3
  fi
done
rm -f "$T"; trap 'rmdir $L 2>/dev/null' EXIT
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 RUYI_TOOLBOX_HOME="${RUYI_TOOLBOX_HOME:-$(command -v cygpath >/dev/null && cygpath -m "$D" || echo "$D")/registry}"
timeout 480 "$@"
