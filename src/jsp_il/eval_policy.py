import torch
import numpy as np

from jsp_il.jsp_instance import (
    build_initial_state,
    state_to_tokens,
    apply_action,
    is_done,
    makespan,
)


@torch.no_grad()
def rollout_policy(model, instance, device="cpu", greedy=True):
    if isinstance(instance, torch.Tensor):
        instance = instance.cpu().numpy()

    state = build_initial_state(instance)
    actions = []
    logit_std = []
    while not is_done(instance, state):
        tokens, mask = state_to_tokens(instance, state)

        tokens_t = torch.tensor(tokens, dtype=torch.float32, device=device).unsqueeze(0)
        mask_t = torch.tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)

        logits = model(tokens_t, mask_t)
        logit_std.append(np.std(np.array(logits.sort().values)[0][-5:]))
        if greedy:
            action = int(torch.argmax(logits, dim=1).item())
            
        else:
            dist = torch.distributions.Categorical(logits=logits)
            action = int(dist.sample().item())

        state = apply_action(instance, state, action)
        actions.append(action)
    import matplotlib.pyplot as plt

    plt.plot(logit_std[:-22])
    plt.xlabel("Step")
    plt.ylabel("Logit Std")
    plt.title("Logit Std over Time")
    plt.grid(True)
    plt.show()
    return {
        "makespan": makespan(state),
        "actions": actions,
    }


@torch.no_grad()
def evaluate_mean_makespan(model, val_instances, device="cpu"):
    model.eval()

    makespans = []
    expert_makespans = []
    gaps = []

    for item in val_instances:
        instance = item["instance"]
        expert_makespan = int(item["expert_makespan"])

        result = rollout_policy(model, instance, device=device, greedy=True)
        ms = int(result["makespan"])

        makespans.append(ms)
        expert_makespans.append(expert_makespan)
        gaps.append((ms - expert_makespan) / max(expert_makespan, 1))

    return {
        "mean_makespan": float(np.mean(makespans)),
        "mean_expert_makespan": float(np.mean(expert_makespans)),
        "mean_gap": float(np.mean(gaps)),
        "median_gap": float(np.median(gaps)),
    }