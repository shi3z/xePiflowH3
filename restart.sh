#!/bin/bash
# restart ComfyUI server (under the machine-wide GPU lock /tmp/b60.lock, as scripts/b60run in xeflash does) on GPU idx 1 (env passes through). usage: [ENV=..] restart.sh
for p in /proc/[0-9]*; do c=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$c" in "../.venv/bin/python main.py"*) kill $(basename $p);; esac; done 2>/dev/null
sleep 6
cd ${XEPI_ROOT:-/data/xepiflow}/ComfyUI
ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:1} SYCL_CACHE_PERSISTENT=1 SYCL_CACHE_DIR=${XEPI_ROOT:-/data/xepiflow}/sycl_cache setsid nohup flock -w ${XF_LOCK_WAIT:-900} ${XF_GPU_LOCK:-/tmp/b60.lock} ../.venv/bin/python main.py --listen 127.0.0.1 --port 8189 $COMFY_ARGS > ../comfy.log 2>&1 &
until curl -s localhost:8189/object_info/KSamplerSelect >/dev/null; do sleep 3; done
