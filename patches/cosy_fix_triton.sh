#!/bin/bash
# 重装 triton-rocm==3.7.1 (修复 libtriton.so 缺 ir 符号的根因)
set -x
V=/tmp/cosy_env3/bin/python
echo "=== 卸载坏 triton ==="
pip3 uninstall -y triton triton-rocm 2>&1 | tail -5
echo "=== 重装 triton-rocm==3.7.1 ==="
pip3 install --no-cache-dir triton-rocm==3.7.1 2>&1 | tail -8
echo "INSTALL_RC=$?"
echo "=== 验证 ir 符号 ==="
python3 -c "
import triton
print('triton', triton.__version__)
from triton._C.libtriton import ir, passes, llvm, amd
print('SYMBOLS OK: ir/passes/llvm/amd 可导入')
import triton.backends
print('backends OK:', sorted(triton.backends.backends.keys()) if hasattr(triton.backends, 'backends') else 'n/a')
" 2>&1 | tail -8
