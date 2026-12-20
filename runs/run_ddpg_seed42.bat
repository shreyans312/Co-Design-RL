@echo off
cd /d "%~dp0.." || exit /b 1
python -u train_rl.py --model ddpg_lognormal --seed 42 --log-every 10 --output-directory runs\ddpg_lognormal_fixed\seed_42 > runs\ddpg_lognormal_fixed_seed42.log 2>&1
