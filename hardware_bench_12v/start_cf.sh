#!/bin/sh
# usage: sh start_cf.sh CF <volts>   48 runs, C versus F, session CF2
#        sh start_cf.sh AE <volts>   100 runs, A-E repeated, session S3, three cells (12 V)
# <volts> = multimeter reading at the driver's 12 V terminals. Resumes automatically; stops before every disturbed-step block.
case "$1" in
  CF) SET="--session CF2" ;;
  AE) SET="--session S3 --order run_order_AE12V.csv --data-dir ../bench_data/AE12V_counted --supply-min 11.4 --supply-max 12.7 --reverse-min 1.25" ;;
  *) echo "first argument must be CF or AE"; exit 1 ;;
esac
[ -n "$2" ] || { echo "give the measured voltage, for example: sh start_cf.sh CF 8.1"; exit 1; }
powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -like '*cue_window*' -and \$_.Name -like 'python*' } | % { Stop-Process -Id \$_.ProcessId -Force }"
python run_bench_cf.py $SET --supply-voltage "$2" --operator NB --no-prompt --cue --link-gate --pause-before-disturbed --load-meter 2>&1 | grep -vE "^$|configuration snapshot|code archived"
