"""Count CUDA kernels, copies and fills in one real Stage 1 rollout chunk."""

import torch
from torch.profiler import DeviceType, ProfilerActivity, profile


def launches_per_step(events, steps):
    """Exclude CPU dispatch events, which duplicate work recorded on the device."""
    count = sum(event.device_type == DeviceType.CUDA for event in events)
    if not count:
        raise RuntimeError("No GPU activities recorded. Check CUDA profiler access.")
    return count / steps


def main():
    from check_stage1 import BUDGET, check, inputs, stage1_world

    from evolutionary_neural_networks.scenarios.runner.chunked_rollout import chunk_length
    from evolutionary_neural_networks.scenarios.world import run_steps
    from evolutionary_neural_networks.sim_adapter.native import cuda_available
    from evolutionary_neural_networks.tensors import tree_stack

    if not cuda_available():
        raise SystemExit("Stage 1 GPU launch counts require a GPU and a CUDA build of Sim")
    with torch.device("cuda"):
        args, cfg, chem, brain = stage1_world()
        worlds = BUDGET["holdout"]["worlds_per_launch"]
        states, genomes = tree_stack([inputs(cfg, chem, brain)] * worlds)
        steps = chunk_length(args.steps)
        run_steps(states, genomes, chem, brain, cfg, 1, rate_start_tick=0)
        torch.cuda.synchronize()
        activities = ["CONCURRENT_KERNEL", "GPU_MEMCPY", "GPU_MEMSET"]
        with profile(activities=[{ProfilerActivity.CUDA: activities}]) as trace:
            final, metrics = run_steps(states, genomes, chem, brain, cfg, steps, rate_start_tick=0)
            torch.cuda.synchronize()
        if metrics["alive"].shape != (worlds, steps, cfg.max_agents) or not (final.step == steps).all():
            raise RuntimeError("Incomplete GPU rollout")
        print(f"{torch.cuda.get_device_name()} with PyTorch {torch.__version__}, {worlds} worlds and {steps} steps")
        rate = launches_per_step(trace.events(), steps)
        if not check("gpu", launches_per_step=rate):
            raise SystemExit("Stage 1 exceeded the GPU launch budget (issue 278)")


if __name__ == "__main__":
    main()
