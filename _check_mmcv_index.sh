#!/bin/bash
echo "=== cu121 index dirs ==="
curl -s --max-time 20 "https://download.openmmlab.com/mmcv/dist/cu121/index.html" | grep -oE 'href="[^"]+"' | head -30
echo "=== torch2.5.0 dir ==="
curl -s --max-time 20 "https://download.openmmlab.com/mmcv/dist/cu121/torch2.5.0/index.html" | grep -oE 'mmcv-2\.1\.0[^"]*\.whl' | sort -u | head -10
echo "=== torch2.5 dir again (raw head) ==="
curl -s -o /dev/null -w '%{http_code}\n' --max-time 20 "https://download.openmmlab.com/mmcv/dist/cu121/torch2.5/index.html"
echo "=== pypi mmcv versions ==="
curl -s --max-time 15 "https://pypi.org/pypi/mmcv/json" | grep -oE '"2\.1\.[0-9]+"' | sort -u | head
