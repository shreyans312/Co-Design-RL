@echo off
cd /d "%~dp0.." || exit /b 1
python -u train_rl.py --model ddpg_lognormal --seed 43 --log-every 10 --output-directory runs\ddpg_lognormal_fixed\seed_43 > runs\ddpg_lognormal_fixed_seed43.log 2>&1
