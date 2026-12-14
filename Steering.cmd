@echo off
chcp 65001 >nul
ssh -t e5 "cd ~/strata/steering-run && python3 -u try_steering.py"
if errorlevel 1 pause
