@echo off
cd /d "%~dp0.." || exit /b 1
python -u train_rl.py --model ddpg_lognormal --seed 44 --log-every 10 --output-directory runs\ddpg_lognormal_fixed\seed_44 > runs\ddpg_lognormal_fixed_seed44.log 2>&1
