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

### A. Basic Template

Ideal for simple tests or single-GPU tasks:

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

### B. Advanced Production Script

For multi-GPU training and high-reliability tasks, we recommend this robust template:
Bash

```
#!/bin/bash
#SBATCH --job-name=train_eole_big
#SBATCH --gres=gpu:4                  # Requesting 4 GPUs
#SBATCH --cpus-per-task=32            # High CPU count for data loading
#SBATCH --mem=350G                    # Memory allocation
#SBATCH --output=logs/eole_%j.log
#SBATCH --error=logs/eole_%j.err

# --- Environment Setup ---
# Ensures the script runs in the directory where it was submitted
cd "$SLURM_SUBMIT_DIR"

# Explicitly isolate assigned GPUs to prevent framework interference
export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES

source /path/to/your/env/bin/activate

# --- Execution ---
export TORCH_NCCL_TIMEOUT=3600
echo "Starting job ${SLURM_JOB_ID} on $(date) with GPUs: $CUDA_VISIBLE_DEVICES"

eole train -config configBIG.yaml

echo "Job finished on $(date)"
```

**Why use these specific commands?**

While the #SBATCH headers request the hardware, the following lines ensure your code executes predictably within a shared cluster environment:

* `cd "$SLURM_SUBMIT_DIR"`: By default, SLURM might initialize a job in a system path. This command forces the environment to switch to the directory where you executed the sbatch command. This ensures your relative file paths (e.g., configBIG.yaml or local datasets) are correctly resolved.
* `export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES`: Although SLURM manages resource allocation, some "eager" libraries (like PyTorch or TensorFlow) may attempt to scan all system GPUs. By re-exporting this variable, you create a strict sandbox. Your process will only "see" its assigned GPUs, preventing accidental memory collisions with other active users.
* `%j` in filenames: Including this placeholder in your logs (e.g., job_%j.log) automatically appends the unique Job ID. This prevents new executions from overwriting the results of previous experiments.

To launch it:

`sbatch train_job.sh`

Where train_job.sh is the name of you script.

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

## 7. Why Non-GPU Tasks Must Also Use SLURM

It is a common misconception that SLURM is only for GPU-bound training. In reality, managing CPU and RAM allocation is just as critical for system stability.

### 7.11. Preventing Memory Thrashing (Swap)

If a user executes a high-RAM process (e.g., data preprocessing or large dataset extraction) outside of SLURM, the Operating System may run out of physical memory. This forces the kernel to use Swap (disk space as RAM), which causes an immediate and catastrophic drop in performance for everyone. SLURM prevents this by ensuring that if 350GB of RAM is reserved for training, it remains physically available.

### 7.22. CPU Affinity and Data Bottlenecks

Deep learning is not just about GPUs; it requires significant CPU power for data augmentation and batch loading. If unmanaged CPU-intensive tasks monopolize the cores, your GPUs will sit idle while waiting for data. Using SLURM ensures your training job has dedicated access to the required number of cores.

### 7.3. System Visibility

By using SLURM for all significant tasks, the squeue command becomes a "single source of truth." It allows the team to see exactly what is consuming resources without having to investigate system-level processes.

**Example: Submitting a CPU-only Job**

If you need to preprocess a dataset or run a script that doesn't require a GPU, use the following template:
Bash

```
#!/bin/bash
#SBATCH --job-name=data_prep
#SBATCH --cpus-per-task=16    # Requesting 16 cores
#SBATCH --mem=128G            # Requesting 128GB of RAM
#SBATCH --gres=gpu:0          # IMPORTANT: Request zero GPUs
#SBATCH --output=logs/prep_%j.log

cd "$SLURM_SUBMIT_DIR"

# Your CPU-intensive command
python prepare_data.py --input /data/raw --output /data/processed
``

 **Policy Rule:** If your task is expected to run for more than 5 minutes or consume more than 8GB of RAM, it must be submitted via SLURM.