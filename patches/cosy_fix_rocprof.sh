#!/bin/bash
# 用系统 ROCm 7.2.4 的 rocprofiler stub 替换 torch wheel 自带的 8.3MB 版
set -e
TL=/usr/local/lib/python3.10/dist-packages/torch/lib

echo "=== 备份 ==="
cp "$TL/librocprofiler-sdk.so" "$TL/librocprofiler-sdk.so.bak8mb"
cp "$TL/librocprofiler-register.so" "$TL/librocprofiler-register.so.bak"

echo "=== 替换为系统 stub ==="
cp /opt/rocm-7.2.4/lib/librocprofiler-sdk.so.1.real "$TL/librocprofiler-sdk.so"
cp /opt/rocm-7.2.4/lib/librocprofiler-register.so.0 "$TL/librocprofiler-register.so"
chmod 755 "$TL/librocprofiler-sdk.so" "$TL/librocprofiler-register.so"

echo "=== 结果 ==="
ls -la "$TL/librocprofiler-sdk.so" "$TL/librocprofiler-register.so"

echo "=== 测试 GPU ==="
export HSA_ENABLE_DXG_DETECTION=1 HIP_VISIBLE_DEVICES=0
/tmp/cosy_env3/bin/python -c "import torch; print('cuda_avail', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')" 2>&1 | tail -5
