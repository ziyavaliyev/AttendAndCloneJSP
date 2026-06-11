import os
import random
from dataclasses import dataclass

import torch
from tqdm import tqdm

from jsp_il.jsp_instance import (
    generate_jsp_instance,
    build_initial_state,
    apply_action,
    state_to_tokens,
    get_ready_ops,
)
from jsp_il.ortools_solver import solve_jsp_ortools


@dataclass
class BCSample:
    tokens: torch.Tensor
    mask: torch.Tensor
    action: torch.Tensor


def expert_order_to_valid_trajectory(instance, expert_order):
    """
    Converts OR-Tools schedule order into valid dispatching decisions.
    At each state, choose the earliest expert operation that is currently ready.
    """
    state = build_initial_state(instance)
    remaining = list(expert_order)

    samples = []

    while remaining:
        ready = set(get_ready_ops(instance, state))

        expert_action = None
        for op_id in remaining:
            if op_id in ready:
                expert_action = op_id
                break

        if expert_action is None:
            raise RuntimeError("No expert action is ready. Expert order inconsistent.")

        tokens, mask = state_to_tokens(instance, state)

        samples.append(
            {
                "tokens": torch.tensor(tokens, dtype=torch.float32),
                "mask": torch.tensor(mask, dtype=torch.bool),
                "action": torch.tensor(expert_action, dtype=torch.long),
            }
        )

        state = apply_action(instance, state, expert_action)
        remaining.remove(expert_action)

    return samples


def randomly_partialize(instance, expert_order, partial_ratio, rng):
    """
    Applies a random number of valid expert actions first, then returns remaining state/order.
    This makes training states more diverse.
    """
    state = build_initial_state(instance)
    remaining = list(expert_order)

    n_partial = int(len(expert_order) * partial_ratio)

    for _ in range(n_partial):
        ready = set(get_ready_ops(instance, state))
        ready_expert_ops = [op for op in remaining if op in ready]

        if not ready_expert_ops:
            break

        # creativity: sometimes follow expert, sometimes pick any expert-ready operation
        if rng.random() < 0.8:
            action = ready_expert_ops[0]
        else:
            action = rng.choice(ready_expert_ops)

        state = apply_action(instance, state, action)
        remaining.remove(action)

    return state, remaining


def expert_order_to_partial_trajectory(instance, expert_order, partial_ratio, rng):
    state, remaining = randomly_partialize(instance, expert_order, partial_ratio, rng)

    samples = []

    while remaining:
        ready = set(get_ready_ops(instance, state))

        expert_action = None
        for op_id in remaining:
            if op_id in ready:
                expert_action = op_id
                break

        if expert_action is None:
            raise RuntimeError("No expert action is ready after partialization.")

        tokens, mask = state_to_tokens(instance, state)

        samples.append(
            {
                "tokens": torch.tensor(tokens, dtype=torch.float32),
                "mask": torch.tensor(mask, dtype=torch.bool),
                "action": torch.tensor(expert_action, dtype=torch.long),
            }
        )

        state = apply_action(instance, state, expert_action)
        remaining.remove(expert_action)

    return samples


def build_bc_dataset(config):
    os.makedirs(os.path.dirname(config["data"]["dataset_path"]), exist_ok=True)

    seed = int(config["seed"])
    rng = random.Random(seed)

    n_jobs = int(config["data"]["n_jobs"])
    n_machines = int(config["data"]["n_machines"])

    n_train = int(config["data"]["n_train_instances"])
    n_val = int(config["data"]["n_val_instances"])

    min_duration = int(config["data"]["min_duration"])
    max_duration = int(config["data"]["max_duration"])
    time_limit = float(config["data"]["expert_time_limit_sec"])

    partial_min = float(config["data"]["partial_min"])
    partial_max = float(config["data"]["partial_max"])

    train_samples = []
    val_instances = []

    print("Generating training expert trajectories...")

    for _ in tqdm(range(n_train)):
        instance = generate_jsp_instance(
            n_jobs=n_jobs,
            n_machines=n_machines,
            min_duration=min_duration,
            max_duration=max_duration,
            rng=rng,
        )

        expert_order, expert_makespan = solve_jsp_ortools(instance, time_limit_sec=time_limit)

        partial_ratio = rng.uniform(partial_min, partial_max)

        samples = expert_order_to_partial_trajectory(
            instance=instance,
            expert_order=expert_order,
            partial_ratio=partial_ratio,
            rng=rng,
        )

        train_samples.extend(samples)

    print("Generating validation instances...")

    for _ in tqdm(range(n_val)):
        instance = generate_jsp_instance(
            n_jobs=n_jobs,
            n_machines=n_machines,
            min_duration=min_duration,
            max_duration=max_duration,
            rng=rng,
        )

        expert_order, expert_makespan = solve_jsp_ortools(instance, time_limit_sec=time_limit)

        val_instances.append(
            {
                "instance": torch.tensor(instance, dtype=torch.long),
                "expert_order": torch.tensor(expert_order, dtype=torch.long),
                "expert_makespan": int(expert_makespan),
            }
        )

    data = {
        "train_samples": train_samples,
        "val_instances": val_instances,
        "config": config,
    }

    torch.save(data, config["data"]["dataset_path"])

    print(f"Saved dataset to {config['data']['dataset_path']}")
    print(f"Train samples: {len(train_samples)}")
    print(f"Val instances: {len(val_instances)}")


class BCDataset(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return s["tokens"], s["mask"], s["action"]


def bc_collate(batch):
    tokens, masks, actions = zip(*batch)
    return (
        torch.stack(tokens, dim=0),
        torch.stack(masks, dim=0),
        torch.stack(actions, dim=0),
    )