## 1. Introduction

When operating in a shared-resource environment, it is critical to acknowledge that GPUs do not natively support process-level concurrency in the same way CPUs do. Once a GPU's VRAM or compute capacity is saturated, subsequent processes will fail to initialize. This often leads to resource contention: if a new task seizes resources during a temporary lull in an active process, the original job will likely crash upon resuming its workload. To mitigate these risks, we require a robust, deterministic scheduling system. To ensure equitable resource distribution and maintain system integrity, we have implemented **SLURM (Simple Linux Utility for Resource Management)**.

### 1.1. What is SLURM?

SLURM is a workload manager that acts as an intermediary between you and the server's hardware. Instead of running processes directly, you request resources (CPUs, RAM, GPUs).

Key benefits:

* Resource Isolation: No more "Out of Memory" errors caused by other users.
* Job Queuing: If the GPUs are busy, SLURM queues your job and starts it automatically once they are free.
* Fairness: It prevents a single user from monopolizing all system resources.

## 2. Essential Commands

| Command | Purpose |
| :--- | :--- |
| `sinfo` | Check the overall status of the cluster nodes. |
| `squeue` | View the current job queue (who is running what). |
| `sbatch <script.sh>` | Submit a non-interactive job to the background. |
| `srun --pty bash` | Start an interactive session (for debugging/testing). |
| `scancel <job_id>` | Terminate a running or pending job. |


## 3. How to Submit a Training Job (sbatch)

To run a heavy training process, you must create a shell script (.sh). SLURM reads the configuration from special headers starting with #SBATCH.

Example Script: train_job.sh

```
#!/bin/bash
#SBATCH --job-name=my_experiment      # Name of the job
#SBATCH --gres=gpu:1                  # Request 1 GPU (e.g., gpu:2 or gpu:4)
#SBATCH --cpus-per-task=8             # Request 8 CPU cores
#SBATCH --mem=64G                     # Request 64GB of RAM
#SBATCH --output=logs/job_%j.log      # Standard output log (%j = Job ID)
#SBATCH --error=logs/job_%j.err       # Error log

# 1. Load your environment

source /path/to/your/env/bin/activate

# 2. Run your code

python train.py --config my_config.yaml
```

To launch it:

`sbatch train_job.sh`

## 4. Interactive Mode (srun)

If you need to test your code or run a quick script interactively, do not run it on the login node. Instead, request an interactive allocation:

`srun --gres=gpu:1 --mem=32G --cpus-per-task=4 --pty bash`

This will grant you a dedicated terminal session within the allocated resources. Once you type exit, the resources are released for others.

## 5. Important Guidelines

* Do Not Use nohup or &: SLURM handles background execution. Once you sbatch, you can safely disconnect from the server.
* Resource Accuracy: Be conservative with RAM requests. Requesting 300GB of RAM for a 10GB task prevents others from working.
* GPU Visibility: SLURM automatically sets the CUDA_VISIBLE_DEVICES environment variable. Your code will only "see" the GPUs you have been assigned.

## 6. Troubleshooting

If your job status is PD (Pending), run squeue to see why.

* (Resources): Waiting for GPUs/RAM to be freed.
* (Priority): Waiting for higher-priority jobs to finish.