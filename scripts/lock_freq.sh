#!/usr/bin/env bash
# Pin CPU/GPU/NPU clocks so that throughput numbers are comparable between runs.
# Requires root. Restores the ondemand governor on exit.
set -euo pipefail

restore() {
    for policy in /sys/devices/system/cpu/cpufreq/policy*; do
        echo ondemand > "$policy/scaling_governor" 2>/dev/null || true
    done
    echo "governor restored to ondemand"
}
trap restore EXIT

for policy in /sys/devices/system/cpu/cpufreq/policy*; do
    echo performance > "$policy/scaling_governor"
done

# NPU and GPU devfreq nodes (names differ across kernel builds).
for node in /sys/class/devfreq/*npu* /sys/class/devfreq/*gpu*; do
    [ -e "$node/userspace/governor" ] || continue
    echo userspace > "$node/governor"
    max=$(cat "$node/max_freq")
    echo "$max" > "$node/userspace/set_freq"
    echo "$(basename "$node") pinned at $max Hz"
done

echo "clocks pinned; press Ctrl-C to restore"
while true; do sleep 60; done
