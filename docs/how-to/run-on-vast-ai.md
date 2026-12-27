---
type: How-To
title: "How to run on a vast.ai box"
description: "Shows how to pack the code, set it up on a rented vast.ai GPU, run an evolution there, and copy the results back."
status: active
tags:
  - training
  - remote
  - gpu
generated:
  by: human+agent
  at: "2026-12-27T00:00:00Z"
stale_after: "2027-06-27"
---

# How to run on a vast.ai box

Use this guide to run a long evolution on a rented GPU.
The pack script puts the committed code in one file.
The setup script fetches [Sim](https://github.com/SlyDucc/sim) from GitHub at the commit in `pyproject.toml`.

## Prerequisites

- A vast.ai account with credit, and your public SSH key in the account settings.
- Commit the changes that you want to run. The pack script packs only `HEAD`.

## Steps

1. Pack the code. To transfer a checkpoint for a warm start or evaluation, add its run folder:

   ```bash
   scripts/remote/pack.sh runs/stage1-run1
   ```

   Packing a run folder copies its files. To continue a saved population on the box, use `--resume-population`
   ([Common flags](run-matter-evolution-stages.md#common-flags)).

2. Choose a CUDA 12.9 development image with `nvcc`, Git, CMake 3.24 or later, and a C++20 compiler.
   Choose 40 GB of disk or more.
3. Copy the SSH port and address from the **Instances** page.
4. Copy the file to the box. Use your port, address, and commit:

   ```bash
   scp -P <port> dist/repo-<commit>.tar.gz root@<address>:~
   ```

5. Log in, unpack the file, and run the setup script:

   ```bash
   ssh -p <port> root@<address>
   tar xzf repo-<commit>.tar.gz && cd repo
   scripts/remote/setup.sh
   ```

6. Check that the CUDA install check finishes without errors.
   The setup script builds Sim with CUDA and tests ticks, reset, sensor readings, and a two-agent step.
7. Start the run in `tmux`, so that it continues when the SSH connection stops:

   ```bash
   tmux new -s run
   .venv/bin/python experiments/evolve/stage1.py --device cuda --out-dir runs/<name>
   ```

   To leave the run, push Ctrl+B, then D. To go back to it, run `tmux attach -t run`.
   To start a new Stage 2 run from the packed Stage 1 checkpoint, use a new output directory:

   ```bash
   .venv/bin/python experiments/evolve/stage2.py --device cuda --init-genome runs/stage1-run1/best_genome.npz \
     --out-dir runs/stage2-warm
   ```

   A warm start initializes a new population from the genome. It does not restore the previous population or random state.
8. Copy the results to your computer:

   ```bash
   rsync -avz -e "ssh -p <port>" root@<address>:~/repo/runs/<name> runs/
   ```

9. Destroy the box on the vast.ai **Instances** page. A stopped box continues to cost money for its disk.

## Run a batch with one command

`scripts/remote/vast_batch.sh` does all the steps for a batch of runs, and destroys the box at the end.

1. Commit the code that you want to run.
2. Write a batch file with one command for each line. Each command runs in `~/repo` on the box, at the same time as the other commands. Write the outputs under `runs/`:

   ```text
   .venv/bin/python experiments/evolve/stage1.py --device cuda --seed 0 --out-dir runs/<name>-s0
   .venv/bin/python experiments/evolve/stage1.py --device cuda --seed 1 --out-dir runs/<name>-s1
   ```

3. Check the price and the budget without renting a box:

   ```bash
   scripts/remote/vast_batch.sh <batch file> --max-hours 2 --dry-run
   ```

4. Run the batch:

   ```bash
   scripts/remote/vast_batch.sh <batch file> --max-hours 2
   ```

The script sets each PyTorch allocator limit to 90 percent of GPU memory divided by the number of commands.
For two commands, it sets `PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.45` for each process.
Include `--device cuda` in each stage command to use the GPU.

The script manages the rental and the results.

- It rents the cheapest verified RTX 5080 with a price of `--max-dph` or less (default `$0.25` for each hour, disk included).
- It does not start if the spent money in the ledger, plus `--max-hours` at that price, is more than `--budget` (default `$5`).
- It copies `runs/` back every 2 minutes, and stops the batch at `--max-hours`.
- If a box reports an error or does not start in 8 minutes, it destroys that box and tries the next offer (up to 3).
- It destroys the box and stops when the batch ends, also after an error, Ctrl+C, a stop signal, or a closed terminal.
- If vast.ai does not confirm that the box is gone, it tries 5 times, prints `DESTROY FAILED` with the box number, and rents no other box.
  Then make sure on the **Instances** page that the box is gone.
- Each box has a label with the batch name. If the rent command fails or hangs, the script looks for the label for 2 minutes.
  If it finds no box, it prints `CHECK BY HAND` with the label. Look for that label on the **Instances** page.
- It adds the hours and the cost to the ledger (`--ledger`, default `runs/vast-ledger.md`). It creates the ledger when it is missing.
  The budget check does not count batches that still run.
  The spent money is the total of all rows, so raise `--budget` or start a new ledger when the total comes near the limit.

To add a file or a folder to the upload, for example a run folder to score, use `--with <path>` one or more times.

## Troubleshooting

- If the CUDA check fails, check the NVIDIA driver and confirm that `nvcc` is on `PATH`.
  Run `scripts/remote/setup.sh` again after you correct the problem.
- **The setup cannot reach the internet:** the box cannot install `uv` or the Python packages. Rent a different box.
- **The pack script shows a warning about uncommitted changes:** commit the changes and pack again.
