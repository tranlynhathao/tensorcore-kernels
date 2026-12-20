#!/usr/bin/env bash
# Runs scripts/t4_suite.sh on a Google Colab T4 runtime through the colab CLI
# (pip install google-colab-cli) and copies the results back.
#
#   scripts/colab.sh up                   start a T4 runtime (uses Colab compute units)
#   scripts/colab.sh push                 copy the working tree to the runtime
#   scripts/colab.sh run OUT PHASE...     run phases there and wait, e.g. run results/t4 build test
#   scripts/colab.sh start OUT PHASE...   start them detached (survives a lost connection)
#   scripts/colab.sh wait OUT             follow a detached run until it ends; its exit status
#   scripts/colab.sh pull OUT             copy OUT back into the working tree
#   scripts/colab.sh down                 stop the runtime
set -euo pipefail

session=${TCK_COLAB_SESSION:-tck-t4}
root=$(cd "$(dirname "$0")/.." && pwd)
remote=/content/tensorcore-kernels

# Runs a shell command on the runtime through its Python kernel (no SSH key needed), streaming
# the output and returning the command's exit status.
remote_sh() {
  colab exec -s "$session" --timeout 0 --env "TCK_CMD=$1" <<'PY'
import os, subprocess, sys
proc = subprocess.Popen(["bash", "-c", os.environ["TCK_CMD"]], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
sys.exit(proc.wait())
PY
}

cmd=${1:?usage: colab.sh up|push|run|pull|down}
shift
case "$cmd" in
up)
  colab new -s "$session" --gpu T4
  remote_sh "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv"
  ;;
push)
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  git -C "$root" ls-files -co --exclude-standard -z |
    tar -C "$root" --null -T - -czf "$tmp/src.tgz"
  colab upload -s "$session" "$tmp/src.tgz" /content/src.tgz
  remote_sh "rm -rf $remote && mkdir -p $remote && tar -xzf /content/src.tgz -C $remote"
  ;;
start)
  out=${1:?usage: colab.sh start OUT PHASE...}
  shift
  remote_sh "cd $remote && mkdir -p $out && rm -f $out/suite.exit &&
      (nohup bash -c 'bash scripts/t4_suite.sh $out $*; echo \$? > $out/suite.exit' > $out/suite.log 2>&1 &)"
  ;;
wait)
  out=${1:?usage: colab.sh wait OUT}
  shown=0
  while :; do
    # Short polls: a dropped connection costs one poll, not the run.
    status=$(remote_sh "cd $remote && cat $out/suite.exit 2>/dev/null; echo ---; tail -n +$((shown + 1)) $out/suite.log" 2>/dev/null) || {
      sleep 15
      continue
    }
    new=${status#*---$'\n'}
    if [ -n "$new" ]; then
      printf '%s\n' "$new"
      shown=$((shown + $(printf '%s\n' "$new" | wc -l)))
    fi
    code=${status%%---*}
    code=${code//[^0-9]/}
    if [ -n "$code" ]; then exit "$code"; fi
    sleep 20
  done
  ;;
run)
  "$0" start "$@"
  "$0" wait "$1"
  ;;
pull)
  out=${1:?usage: colab.sh pull OUT}
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  remote_sh "cd $remote && tar -czf /content/out.tgz $out"
  colab download -s "$session" /content/out.tgz "$tmp/out.tgz"
  tar -xzf "$tmp/out.tgz" -C "$root"
  ;;
down)
  colab stop -s "$session"
  ;;
*)
  echo "unknown command: $cmd" >&2
  exit 2
  ;;
esac
