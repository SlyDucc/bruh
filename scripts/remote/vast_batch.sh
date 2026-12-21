#!/usr/bin/env bash
# Run a batch of commands on the cheapest rented RTX 5080 on vast.ai, then destroy the box.
#
# Usage: scripts/remote/vast_batch.sh BATCH_FILE [--max-dph 0.25] [--max-hours 2] [--budget 5] [--disk 25]
#                              [--ledger runs/vast-ledger.md] [--with PATH]... [--dry-run]
#
# BATCH_FILE: one shell command per line (blank lines and lines starting with # are skipped). Each command runs
# in ~/repo on the box, in its own tmux session, at the same time as the others. Each gets
# XLA_PYTHON_CLIENT_MEM_FRACTION = 0.9 / (number of commands). Write outputs under runs/.
#
# --with PATH adds a file or folder (for example a run folder to score, or an untracked script) to the upload.
#
# Cost guards:
# - Picks the cheapest verified 5080 with reliability >= 0.97 and price <= --max-dph ($/h, all costs included).
# - Refuses to start when (spent so far in the ledger) + max-hours * price is more than --budget.
# - Stops the batch at --max-hours, copies runs/ back, and always destroys the box on exit (also on errors and
#   Ctrl+C). Copies runs/ back every poll, so a lost box loses at most one poll interval of results.
# - Adds a row with the real hours and cost to the ledger, and creates the ledger when it is missing.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"

batch="${1:?usage: scripts/remote/vast_batch.sh BATCH_FILE [options]}"
shift
max_dph=0.25 max_hours=2 budget=5 disk=25 ledger="runs/vast-ledger.md" dry_run=0 poll=120
extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --max-dph) max_dph="$2"; shift 2 ;;
        --max-hours) max_hours="$2"; shift 2 ;;
        --budget) budget="$2"; shift 2 ;;
        --disk) disk="$2"; shift 2 ;;
        --ledger) ledger="$2"; shift 2 ;;
        --with) extra+=("$2"); shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ -f "$batch" ]] || { echo "missing batch file: $batch" >&2; exit 2; }
mapfile -t cmds < <(grep -vE '^\s*(#|$)' "$batch")
n=${#cmds[@]}
[[ $n -gt 0 ]] || { echo "no commands in $batch" >&2; exit 2; }
tag="$(basename "$batch" .txt)"
mem=$(python3 -c "print(round(0.9 / $n, 2))")

spent=0
if [[ -f "$ledger" ]]; then
    spent=$(python3 - "$ledger" <<'EOF'
import re, sys
total = 0.0
for line in open(sys.argv[1]):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) == 5 and re.fullmatch(r"\$\d+(\.\d+)?", cells[3]):
        total += float(cells[3][1:])
print(f"{total:.2f}")
EOF
)
fi

offer_json=$(vastai search offers \
    "gpu_name=RTX_5080 num_gpus=1 rentable=true verified=true reliability>=0.97 dph<=$max_dph disk_space>=$disk cuda_vers>=12.8" \
    -o 'dph+' --storage "$disk" --raw)
read -r offer dph where < <(python3 -c '
import json, sys
o = json.loads(sys.argv[1])
if not o:
    sys.exit("no 5080 offer under the price cap")
print(o[0]["id"], round(o[0]["dph_total"], 4), o[0].get("geolocation", "?").replace(" ", "_"))
' "$offer_json")
worst=$(python3 -c "print(round($spent + $max_hours * $dph, 2))")
echo "batch: $n commands, mem fraction $mem each; offer $offer at \$$dph/h ($where)"
echo "budget: spent \$$spent, worst case after this batch \$$worst of \$$budget"
if python3 -c "import sys; sys.exit(0 if $worst <= $budget else 1)"; then :; else
    echo "refusing: the batch could exceed the budget. Lower --max-hours or raise --budget." >&2
    exit 3
fi
for c in "${cmds[@]}"; do echo "  run: $c"; done
for x in "${extra[@]}"; do [[ -e "$x" ]] || { echo "missing --with path: $x" >&2; exit 2; }; echo "  with: $x"; done
[[ $dry_run -eq 1 ]] && { echo "dry run: nothing rented"; exit 0; }

tarball=$(scripts/remote/pack.sh "${extra[@]}" | sed -n 's/^wrote \(\S*\) .*/\1/p')
[[ -f "$tarball" ]] || { echo "packing failed" >&2; exit 1; }

instance=""
start=$(date +%s)
# A signal during `create` or `destroy` waits until the instance id is known or the box is gone.
hold=0 stopped=0
on_signal() {
    stopped=$1
    [[ $hold -eq 1 ]] || exit "$stopped"
}
release_signals() {
    hold=0
    [[ $stopped -eq 0 ]] || exit "$stopped"
}
destroy() {
    if [[ -n "$instance" ]]; then
        echo "destroying instance $instance"
        (trap '' INT TERM; echo y | vastai destroy instance "$instance" > /dev/null) || echo "DESTROY FAILED: destroy $instance by hand" >&2
        local hours cost
        hours=$(python3 -c "print(round(($(date +%s) - $start) / 3600, 2))")
        cost=$(python3 -c "print(f'{$hours * $dph:.2f}')")
        echo "box time ${hours} h, about \$$cost"
        if [[ ! -f "$ledger" ]]; then
            mkdir -p "$(dirname "$ledger")"
            printf '| Date | Box | Hours | Cost | Batch |\n| --- | --- | --- | --- | --- |\n' > "$ledger"
        fi
        python3 - "$ledger" "$(date +%F)" "$instance ($where, \$$dph/h)" "$hours" "$cost" "$(basename "$batch")" <<'EOF'
import re, sys
path, date, box, hours, cost, what = sys.argv[1:]
lines = open(path).read().splitlines()
row = f"| {date} | {box} | {hours} | ${cost} | {what} |"
idx = next((i for i, l in enumerate(lines) if "**$" in l and " of $" in l), len(lines))
lines.insert(idx, row)
total = 0.0
for l in lines:
    cells = [c.strip() for c in l.strip().strip("|").split("|")]
    if len(cells) == 5 and re.fullmatch(r"\$\d+(\.\d+)?", cells[3]):
        total += float(cells[3][1:])
for i, l in enumerate(lines):
    if "**$" in l and " of $" in l:
        lines[i] = re.sub(r"\*\*\$[\d.]+ of", f"**${total:.2f} of", l)
open(path, "w").write("\n".join(lines) + "\n")
EOF
        instance=""
    fi
}
trap 'hold=1; destroy' EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM

# Try up to 3 offers, cheapest first. A host that reports an error, or does not start in 8 minutes, is destroyed
# (its few minutes go to the ledger) and the next offer is tried.
mapfile -t offers < <(python3 -c '
import json, sys
for o in json.loads(sys.argv[1])[:3]:
    print(o["id"], round(o["dph_total"], 4), o.get("geolocation", "?").replace(" ", "_"))
' "$offer_json")
status="none"
for line in "${offers[@]}"; do
    read -r offer dph where <<< "$line"
    start=$(date +%s)
    hold=1
    created=$(trap '' INT TERM; vastai create instance "$offer" --image nvidia/cuda:12.8.1-runtime-ubuntu24.04 --disk "$disk" --ssh \
        --direct --onstart-cmd "apt-get update && apt-get install -y git curl tmux rsync ca-certificates" --raw)
    instance=$(python3 -c 'import json, sys; print(json.loads(sys.argv[1])["new_contract"])' "$created")
    release_signals
    echo "created instance $instance (offer $offer, \$$dph/h, $where)"
    host="" port=""
    for _ in $(seq 1 32); do
        info=$(vastai show instance "$instance" --raw 2>/dev/null || true)
        read -r status host port < <(python3 -c '
import json, sys
try:
    d = json.loads(sys.argv[1])
except Exception:
    print("unknown - -"); sys.exit()
msg = str(d.get("status_msg") or "")
if "error" in msg.lower() or d.get("actual_status") in ("exited", "offline"):
    print("failed - -"); sys.exit()
host = d.get("public_ipaddr") or d.get("ssh_host") or "-"
ports = (d.get("ports") or {}).get("22/tcp") or []
port = ports[0]["HostPort"] if ports else d.get("ssh_port") or "-"
print(d.get("actual_status") or "unknown", str(host).strip(), port)
' "$info")
        [[ "$status" == failed ]] && break
        [[ "$status" == running && "$host" != - ]] && break
        sleep 15
    done
    [[ "$status" == running ]] && break
    echo "instance $instance did not start ($status); trying the next offer" >&2
    hold=1
    destroy
    release_signals
done
[[ "$status" == running ]] || { echo "no box started" >&2; exit 1; }
ssh_opts=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -p "$port")
remote() { ssh "${ssh_opts[@]}" "root@$host" "$@"; }
for _ in $(seq 1 40); do
    remote 'command -v tmux && command -v rsync && command -v git' > /dev/null 2>&1 && break
    sleep 15
done
echo "box ready at $host:$port"

scp -P "$port" -o StrictHostKeyChecking=accept-new "$tarball" "root@$host:~/"
remote "tar xzf ~/$(basename "$tarball") && cd ~/repo && scripts/remote/setup.sh" | tail -3

for i in "${!cmds[@]}"; do
    q=$(printf '%q' "${cmds[$i]}")
    remote "cd ~/repo && mkdir -p runs && tmux new -d -s j$i \"export XLA_PYTHON_CLIENT_MEM_FRACTION=$mem; \
        bash -c $q > runs/$tag-j$i.log 2>&1; echo EXIT \\\$? >> runs/$tag-j$i.log; touch runs/.$tag-done-j$i\""
done
echo "started $n commands; polling every ${poll}s, stopping at ${max_hours} h"

deadline=$((start + $(python3 -c "print(int($max_hours * 3600))")))
while true; do
    sleep "$poll"
    rsync -az -e "ssh ${ssh_opts[*]}" "root@$host:~/repo/runs/" runs/ || echo "rsync failed, will retry"
    done_n=$(remote "ls ~/repo/runs/.$tag-done-j* 2>/dev/null | wc -l" || echo 0)
    echo "$(date +%H:%M) done $done_n/$n"
    [[ "$done_n" -ge "$n" ]] && break
    if [[ $(date +%s) -ge $deadline ]]; then
        echo "time limit reached: stopping the batch" >&2
        break
    fi
done
rsync -az -e "ssh ${ssh_opts[*]}" "root@$host:~/repo/runs/" runs/ || true
grep -H "^EXIT" runs/$tag-j*.log 2>/dev/null || true
echo "results are in runs/"
