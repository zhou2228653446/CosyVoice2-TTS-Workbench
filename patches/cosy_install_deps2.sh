#!/bin/bash
# 补装 pyparsing(新版) + beautifulsoup4 (matplotlib/gdown 的依赖)
set -x
LOG=/tmp/cosy_deps2.log
echo "=== START $(date) ===" > $LOG
pip3 install --no-deps --no-cache-dir pyparsing beautifulsoup4 >> $LOG 2>&1
echo "RC=$?" >> $LOG
echo "=== VERIFY ===" >> $LOG
/tmp/cosy_env3/bin/python -c "import matplotlib; print('matplotlib', matplotlib.__version__)" >> $LOG 2>&1
/tmp/cosy_env3/bin/python -c "import gdown; print('gdown', gdown.__version__)" >> $LOG 2>&1
echo "=== DONE $(date) ===" >> $LOG
