@echo off
cd /d "%~dp0.." || exit /b 1
python -u runs\fixed_design_actor_check.py > runs\fixed_design_actor_check.log 2>&1
