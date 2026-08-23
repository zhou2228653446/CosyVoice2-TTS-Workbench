#!/bin/bash
# 批量补装 CosyVoice/Matcha 推理缺失依赖 (--no-deps 防动 torch)
set -x
LOG=/tmp/cosy_deps.log
echo "=== START $(date) ===" > $LOG
pip3 install --no-deps --no-cache-dir \
    matplotlib einops inflect Unidecode conformer==0.3.2 rich \
    gdown wget tensorboard librosa pandas pyworld protobuf==4.25 \
    x-transformers wetext torchcodec==0.9.1 \
    >> $LOG 2>&1
echo "RC=$?" >> $LOG
echo "=== VERIFY ===" >> $LOG
for m in matplotlib einops inflect Unidecode conformer rich gdown wget tensorboard librosa pandas pyworld protobuf x_transformers wetext torchcodec; do
  /tmp/cosy_env3/bin/python -c "import $m" 2>>$LOG && echo "$m OK" >> $LOG || echo "$m FAIL" >> $LOG
done
echo "=== DONE $(date) ===" >> $LOG
