![arch](plots/arch.png)

![fig1_deep](plots/fig1_deep.png)

![fig1_looped](plots/fig1_looped.png)

![fig1_looped_invL](plots/fig1_looped_invL.png)

#### Proof:
- proof for deep models is in the noci et. al appendix A.3 (2206.03126v1.pdf) I have tried to replicate the same proof for Looped models (looped_appendix_A3.pdf) - where one thing changes in the Skip connection with a correlated branch so we do not have E[A|B] =0 for D = alpha*A + B - so for loop model we need to deal with one extra term everywhere.

#### 0. one-time setup
```
sbatch slurm/setup_env.sh        # conda env
sbatch slurm/prep_data.sh        # download + tokenise IWSLT'14 De-En
```
#### 1. training: 16 runs (deep/looped × L=6,8,12,24 × α=1,1/√L) + init check
```
bash slurm/submit_all.sh
```
#### 2. extra 4 runs for fig1_looped_invL.png (looped, α=1/L)
```
for L in 6 8 12 24; do
  sbatch --job-name=noci_looped_L${L}_ainvL slurm/job.sh looped $L invL
done
```
#### 3. after all jobs finish 
```
sbatch slurm/plot.sh             # -> fig1_deep.png, fig1_looped.png, fig1_looped_invL.png, fig_init.png, RESULTS_table.md
```

#### If I plot decoder only
![fig1_deep](plots/fig1_deep_decoder.png)

![fig1_looped](plots/fig1_looped_decoder.png)

![fig1_looped_invL](plots/fig1_looped_decoder_invL.png)