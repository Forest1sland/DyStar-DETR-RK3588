#!/usr/bin/env bash
# Pin CPU/GPU/NPU/DDR clocks so that latency numbers are reproducible between runs.
#
# Why min_freq = max_freq and not the userspace governor: the RK3588 BSP kernel
# used on ROCK 5B exposes only rknpu_ondemand / dmc_ondemand / simple_ondemand on
# the devfreq nodes -- there is no `userspace` governor and no `set_freq` node.
# The reliable way to pin is to raise min_freq to max_freq, which every devfreq
# device accepts.
#
# DDR matters: dmc_ondemand idles at 1.56 GHz and only boosts to 2.11 GHz under
# load. The split pipeline moves ~9 MB of feature maps per frame through CPU
# memory, so an unpinned DMC alone moves single-frame latency by ~10%. Earlier
# versions of this script pinned only NPU/GPU and silently left DDR ondemand.
#
# Without pinning, the Mali GPU idles at 300 MHz (its min_freq) and the NPU runs
# rknpu_ondemand; measured end-to-end latency then moves by up to 1.5x between
# runs. Always record `cur_freq` next to any published number.
#
#   sudo ./lock_freq.sh          # pin, hold until Ctrl-C, then restore
#   sudo ./lock_freq.sh once     # pin and exit (clocks stay pinned)
#   sudo ./lock_freq.sh restore  # undo a previous `once`
#
# Requires root.
set -euo pipefail

MIN_BACKUP_FILE=/tmp/lock_freq_min_backup

pin() {
    for policy in /sys/devices/system/cpu/cpufreq/policy*; do
        echo performance > "$policy/scaling_governor"
    done
    : > "$MIN_BACKUP_FILE"
    for node in /sys/class/devfreq/*npu* /sys/class/devfreq/*gpu* /sys/class/devfreq/*dmc*; do
        [ -e "$node/min_freq" ] || continue
        echo "$node $(cat "$node/min_freq")" >> "$MIN_BACKUP_FILE"
        echo "$(cat "$node/max_freq")" > "$node/min_freq"
        echo "$(basename "$node") pinned: min_freq=$(cat "$node/min_freq") cur_freq=$(cat "$node/cur_freq")"
    done
    for policy in /sys/devices/system/cpu/cpufreq/policy*; do
        echo "$(basename "$policy") governor=$(cat "$policy/scaling_governor") cur=$(cat "$policy/scaling_cur_freq")"
    done
    echo "ddr: cur_freq=$(cat /sys/class/devfreq/dmc/cur_freq 2>/dev/null || echo n/a)"
}

restore() {
    for policy in /sys/devices/system/cpu/cpufreq/policy*; do
        echo ondemand > "$policy/scaling_governor" 2>/dev/null || true
    done
    if [ -s "$MIN_BACKUP_FILE" ]; then
        while read -r node freq; do
            echo "$freq" > "$node/min_freq" 2>/dev/null || true
        done < "$MIN_BACKUP_FILE"
    fi
    echo "restored: cpu=ondemand, npu/gpu/ddr min_freq back to device minimum"
}

case "${1:-hold}" in
    once)
        pin
        ;;
    restore)
        restore
        ;;
    hold)
        trap restore EXIT
        pin
        echo "clocks pinned; press Ctrl-C to restore"
        while true; do sleep 60; done
        ;;
    *)
        echo "usage: $0 [hold|once|restore]" >&2
        exit 1
        ;;
esac
