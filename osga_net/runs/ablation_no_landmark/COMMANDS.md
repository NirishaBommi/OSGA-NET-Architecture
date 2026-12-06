# Commands for ablation_no_landmark

```powershell
'C:\Users\Hemanth\Downloads\OSGA-NET-Architecture-main\OSGA-NET-Architecture-main\osga_net\.venv\Scripts\python.exe' -u train.py --out 'runs\ablation_no_landmark' --variant no_landmark --epochs1 0 --epochs2 40 --splits data/splits.csv --img_size 384 --batch_size 8 --accum_steps 4 --lr 1.5e-4 --backbone_lr_mult 1.0 --weight_decay 1e-4 --lam 0.3 --sigma 6.0 --patience 10 --workers 4 --amp --seed 42 --log_every 200
'C:\Users\Hemanth\Downloads\OSGA-NET-Architecture-main\OSGA-NET-Architecture-main\osga_net\.venv\Scripts\python.exe' evaluate.py --ckpt 'runs\ablation_no_landmark\best.pt' --splits data/splits.csv --split val
'C:\Users\Hemanth\Downloads\OSGA-NET-Architecture-main\OSGA-NET-Architecture-main\osga_net\.venv\Scripts\python.exe' evaluate.py --ckpt 'runs\ablation_no_landmark\best.pt' --splits data/splits.csv --split test
```
