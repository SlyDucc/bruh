#!/usr/bin/env bash
# Run a batch of commands on the cheapest rented RTX 5080 on vast.ai, then destroy the box.
#
# Usage: scripts/remote/vast_batch.sh BATCH_FILE [--max-dph 0.25] [--max-hours 2] [--budget 5] [--disk 25]
#                              [--ledger runs/vast-ledger.md] [--with PATH]... [--dry-run]
#
# BATCH_FILE: one shell command per line (blank lines and lines starting with # are skipped). Each command runs
# in ~/repo on the box, in its own tmux session, at the same time as the others. Each gets
# a PyTorch allocation limit of 0.9 / (number of commands). Use --device cuda and write outputs under runs/.
#
# --with PATH adds a file or folder (for example a run folder to score, or an untracked script) to the upload.
#
# Cost guards:
# - Picks the cheapest verified 5080 with reliability >= 0.97 and price <= --max-dph ($/h, all costs included).
# - Refuses to start when (spent so far in the ledger) + max-hours * price is more than --budget.
# - Stops the batch at --max-hours, copies runs/ back, and always destroys the box on exit (also on errors,
#   Ctrl+C and a closed terminal). Copies runs/ back on every poll to keep intermediate results.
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
mem=$(python3 -c "print(0.9 / $n)")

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

criteria="gpu_name=RTX_5080 num_gpus=1 rentable=true verified=true reliability>=0.97"
criteria+=" dph<=$max_dph disk_space>=$disk cuda_vers>=12.9"
offer_json=$(vastai search offers "$criteria" -o 'dph+' --storage "$disk" --raw)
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
# Each rental gets its own label, which finds the box again when `create` fails after the rental.
label=""
# A signal while a box is rented or destroyed waits until the instance id is known or the box is gone. The
# subshells that do this work ignore signals, because Ctrl+C reaches every process of the terminal.
# Bash can fail to parse a trap when the signal arrives while it reads a `$(...)`, and then it exits at once. So the
# code from here to the running box passes values through files in `work`.
work=$(mktemp -d)
hold=0 stopped=0
on_signal() {
    stopped=$1
    if [[ $hold -eq 1 ]]; then
        echo "stopping after the current vast.ai call" >&2 || true
        return 0
    fi
    finish "$stopped"
}
release_signals() {
    hold=0
    [[ $stopped -eq 0 ]] || finish "$stopped"
}
# Clean up and exit. A signal handler calls this too and not `exit`, because an `exit` inside an `exit` that has just
# begun skips the EXIT trap.
finish() {
    trap '' HUP INT QUIT TERM
    set +e
    local code=$1
    destroy || { [[ $code -ne 0 ]] || code=1; }
    rm -r "$work"
    trap - EXIT
    exit "$code"
}
# Run a command with a time limit in seconds. Unlike `timeout`, this never undoes `trap ''` in the caller.
limit() {
    python3 -c '
import subprocess, sys
try:
    sys.exit(subprocess.run(sys.argv[2:], timeout=float(sys.argv[1])).returncode)
except subprocess.TimeoutExpired:
    sys.exit(124)
' "$@"
}
# Print the id of the box with the current label, or nothing.
find_box() {
    local rows
    rows=$(limit 20 vastai show instances --raw < /dev/null)
    python3 -c '
import json, sys
rows = json.loads(sys.argv[1])
rows = rows.get("instances", []) if isinstance(rows, dict) else rows
print(next((r["id"] for r in rows if r.get("label") == sys.argv[2]), ""))
' "$rows" "$label" 2> /dev/null
}
# Rent an offer and print the instance id. `create` can fail or hang after the rental, so then look for the label
# for two minutes. A new box can take a while to show up in the list.
create_box() {
    local out id
    local packages="git curl tmux rsync ca-certificates build-essential cmake"
    if [[ ! -e "$work/asked-$label" ]]; then
        : > "$work/asked-$label" || return 1
        # One try only: a retry after a lost answer gets a refusal, although the first try rented the box.
        out=$(limit 180 vastai --retry 1 create instance "$1" --image nvidia/cuda:12.9.1-devel-ubuntu24.04 \
            --disk "$disk" --ssh --direct --label "$label" --raw \
            --onstart-cmd "apt-get update && apt-get install -y $packages" \
            < /dev/null 2> "$work/error")
        id=$(python3 -c 'import json, sys; print(int(json.loads(sys.argv[1])["new_contract"]))' "$out" 2> /dev/null)
        [[ -n "$id" ]] && { echo "$id"; return 0; }
        out+=$(< "$work/error")
        echo "create gave no instance id: ${out:-no output}" >&2
        # The API answers a refused offer with `success: false` or an HTTP 4xx code.
        if grep -qE '"success": false|"status_code": 4[0-9]{2}|Failed with error 4[0-9]{2}' <<< "$out"; then
            echo "vast.ai refused the offer, so no box was rented" >&2
            return 1
        fi
    fi
    echo "looking for a box with the label $label" >&2
    for _ in $(seq 1 12); do
        sleep 10
        id=$(find_box)
        [[ -n "$id" ]] && { echo "$id"; return 0; }
    done
    echo "CHECK BY HAND: a box can still be running. Destroy a box with the label $label" >&2
    return 1
}
# `vastai destroy` can report an error and still exit with 0, so only its success message counts.
destroy_box() {
    local out
    for _ in 1 2 3 4 5; do
        out=$(echo y | limit 60 vastai destroy instance "$1" 2>&1)
        [[ "$out" == *"destroying instance $1"* ]] && return 0
        sleep 5
    done
    echo "DESTROY FAILED: make sure that $1 is gone. vast.ai said: $out" >&2
    return 1
}
add_to_ledger() {
    local hours cost
    hours=$(python3 -c "print(round(($(date +%s) - $start) / 3600, 2))")
    cost=$(python3 -c "print(f'{$hours * $dph:.2f}')")
    echo "box time ${hours} h, about \$$cost"
    mkdir -p "$(dirname "$ledger")"
    python3 - "$ledger" "$(date +%F)" "$instance ($where, \$$dph/h)" "$hours" "$cost" "$(basename "$batch")" <<'EOF'
import fcntl, re, sys
path, date, box, hours, cost, what = sys.argv[1:]
with open(path, "a+") as ledger:
    fcntl.flock(ledger, fcntl.LOCK_EX)  # Batches that run at the same time share the ledger.
    ledger.seek(0)
    lines = ledger.read().splitlines() or ["| Date | Box | Hours | Cost | Batch |", "| --- | --- | --- | --- | --- |"]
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
    ledger.truncate(0)
    ledger.write("\n".join(lines) + "\n")
EOF
}
# Destroy the current box and record its cost. Fail when the box may still run.
destroy() {
    [[ -n "$instance" ]] || return 0
    local gone=129
    # A signal can end the subshell before its trap is set. Nothing is done by then, so start again.
    while [[ $gone -gt 128 ]]; do
        gone=0
        end_rental || gone=$?
    done
    instance=""
    return "$gone"
}
end_rental() {
    (
        trap '' HUP INT QUIT TERM
        set +e
        [[ ! -e "$work/ended-$label" ]] || exit "$(< "$work/ended-$label")"
        echo "destroying instance $instance"
        destroy_box "$instance"
        gone=$?
        add_to_ledger
        echo "$gone" > "$work/ended-$label"
        exit "$gone"
    )
}
# A closed terminal or pipe makes each `echo` fail. That must not end the cleanup.
trap '' PIPE
trap 'finish $?' EXIT
trap 'on_signal 129' HUP
trap 'on_signal 130' INT
trap 'on_signal 131' QUIT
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
    printf -v start '%(%s)T' -1
    hold=1
    label="$tag-$start-$$-$offer"
    echo "renting offer $offer with the label $label. A stop during this call waits for its result, 10 minutes at most"
    # A signal can end this subshell early, as in `destroy`. The next round then looks for a box with the label.
    code=129
    while [[ $code -gt 128 ]]; do
        code=0
        (trap '' HUP INT QUIT TERM; set +e; create_box "$offer") > "$work/id" || code=$?
        [[ -e "$work/asked-$label" ]] || release_signals
    done
    [[ $code -eq 0 ]] || { release_signals; exit 1; }
    # A signal can also interrupt `read`, so try twice.
    read -r instance < "$work/id" || read -r instance < "$work/id" || {
        echo "CHECK BY HAND: destroy a box with the label $label" >&2
        exit 1
    }
    release_signals
    echo "created instance $instance (offer $offer, \$$dph/h, $where)"
    host="" port=""
    for _ in {1..32}; do
        vastai show instance "$instance" --raw > "$work/info" 2>/dev/null || true
        # Keep polling a slow GPU host without starting Python again for identical replies.
        if ! cmp -s "$work/info" "$work/seen-$label"; then
            python3 -c '
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    print("unknown - -"); sys.exit()
msg = str(d.get("status_msg") or "")
if "error" in msg.lower() or d.get("actual_status") in ("exited", "offline"):
    print("failed - -"); sys.exit()
host = d.get("public_ipaddr") or d.get("ssh_host") or "-"
ports = (d.get("ports") or {}).get("22/tcp") or []
port = ports[0]["HostPort"] if ports else d.get("ssh_port") or "-"
print(d.get("actual_status") or "unknown", str(host).strip(), port)
' "$work/info" > "$work/state"
            mv "$work/info" "$work/seen-$label"
        fi
        read -r status host port < "$work/state"
        [[ "$status" == failed ]] && break
        [[ "$status" == running && "$host" != - ]] && break
        sleep 15
    done
    [[ "$status" == running ]] && break
    echo "instance $instance did not start ($status); trying the next offer" >&2
    hold=1
    destroy || exit 1
    release_signals
done
[[ "$status" == running ]] || { echo "no box started" >&2; exit 1; }
ssh_opts=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -p "$port")
remote() { ssh "${ssh_opts[@]}" "root@$host" "$@"; }
for attempt in $(seq 1 40); do
    remote 'for tool in tmux rsync git cmake g++ nvcc; do command -v "$tool" || exit 1; done' >/dev/null 2>&1 && break
    [[ "$attempt" != 40 ]] || { echo "remote setup tools are unavailable" >&2; exit 1; }
    sleep 15
done
echo "box ready at $host:$port"

scp -P "$port" -o StrictHostKeyChecking=accept-new "$tarball" "root@$host:~/"
remote "tar xzf ~/$(basename "$tarball") && cd ~/repo && scripts/remote/setup.sh" | tail -3

for i in "${!cmds[@]}"; do
    # Each `%q` protects the text from one shell: the one in tmux, then the one that ssh starts.
    log="runs/$tag-j$i.log"
    session="export PYTORCH_ALLOC_CONF=per_process_memory_fraction:$mem; "
    session+="bash -c $(printf '%q' "${cmds[$i]}") > $log 2>&1; "
    session+="echo EXIT \$? >> $log; touch runs/.$tag-done-j$i"
    remote "cd ~/repo && mkdir -p runs && tmux new -d -s j$i $(printf '%q' "$session")"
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
