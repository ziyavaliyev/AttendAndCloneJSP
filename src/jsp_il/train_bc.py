import argparse
import os
import yaml
import random
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb

from jsp_il.dataset import build_bc_dataset, BCDataset, bc_collate
from jsp_il.model import JSPTransformerPolicy
from jsp_il.eval_policy import evaluate_mean_makespan


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(config_device):
    if config_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return config_device


def masked_accuracy(logits, actions):
    pred = torch.argmax(logits, dim=1)
    return (pred == actions).float().mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/bc_10x10.yaml")
    parser.add_argument("--build_dataset", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    set_seed(int(config["seed"]))

    if args.build_dataset or not os.path.exists(config["data"]["dataset_path"]):
        build_bc_dataset(config)

    data = torch.load(config["data"]["dataset_path"], map_location="cpu")

    train_samples = data["train_samples"]
    val_instances = data["val_instances"]

    device = get_device(config["training"]["device"])

    dataset = BCDataset(train_samples)
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        collate_fn=bc_collate,
        num_workers=0,
    )

    n_tokens = int(config["data"]["n_jobs"]) * int(config["data"]["n_machines"])

    model = JSPTransformerPolicy(
        token_dim=int(config["model"]["token_dim"]),
        hidden_dim=int(config["model"]["hidden_dim"]),
        n_heads=int(config["model"]["n_heads"]),
        n_layers=int(config["model"]["n_layers"]),
        dropout=float(config["model"]["dropout"]),
        n_tokens=n_tokens,
        pos_encoding=config["model"].get("pos_encoding", "sinusoidal"),
        max_tokens=int(config["model"].get("max_tokens", 2000)),
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["lr"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )

    use_wandb = bool(config["logging"]["use_wandb"])

    if use_wandb:
        wandb.init(
            project=config["logging"]["project"],
            name=config["logging"]["run_name"],
            config=config,
        )

    os.makedirs("runs", exist_ok=True)
    run_dir = os.path.join("runs", config["logging"]["run_name"])
    os.makedirs(run_dir, exist_ok=True)

    best_val_gap = float("inf")

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        model.train()

        losses = []
        accs = []

        pbar = tqdm(loader, desc=f"Epoch {epoch}")

        for tokens, masks, actions in pbar:
            tokens = tokens.to(device)
            masks = masks.to(device)
            actions = actions.to(device)

            logits = model(tokens, masks)

            loss = F.cross_entropy(logits, actions, label_smoothing=config["training"].get("label_smoothing", 0.0))

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            acc = masked_accuracy(logits.detach(), actions)

            losses.append(float(loss.item()))
            accs.append(acc)

            pbar.set_postfix(
                loss=np.mean(losses),
                acc=np.mean(accs),
            )

        log = {
            "epoch": epoch,
            "train/loss": float(np.mean(losses)),
            "train/accuracy": float(np.mean(accs)),
        }

        if epoch % int(config["training"]["val_every"]) == 0:
            val_metrics = evaluate_mean_makespan(
                model=model,
                val_instances=val_instances,
                device=device,
            )

            log.update({
                "val/mean_makespan": val_metrics["mean_makespan"],
                "val/mean_expert_makespan": val_metrics["mean_expert_makespan"],
                "val/mean_gap": val_metrics["mean_gap"],
                "val/median_gap": val_metrics["median_gap"],
            })

            if val_metrics["mean_gap"] < best_val_gap:
                best_val_gap = val_metrics["mean_gap"]
                torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))

                with open(os.path.join(run_dir, "best_metrics.json"), "w") as f:
                    json.dump(val_metrics, f, indent=2)

        print(log)

        if use_wandb:
            wandb.log(log)

    torch.save(model.state_dict(), os.path.join(run_dir, "last_model.pt"))

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()