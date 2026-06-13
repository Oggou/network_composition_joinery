"""E0-a: probe conventionally-trained models (transformer + MLP).

Also houses the shared experiment runner imported by run_e0b.py.

Run from the repo root:
    python scripts/run_e0a.py
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

import datetime
import yaml
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tasks
import partitions as P
from probe import capture_covariance_data, union_covariance, evaluate_partition
from train import build_transformer, build_mlp, train_model


# --------------------------------------------------------------------------- #
def step_zero_cuda_check():
    if not torch.cuda.is_available():
        print("STEP ZERO FAILED: torch.cuda.is_available() is False. Stopping.")
        sys.exit(1)
    print(f"STEP ZERO OK: CUDA device = {torch.cuda.get_device_name(0)}")


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def natural_partitions_for(model_kind, cfg):
    if model_kind == "mlp":
        return P.mlp_partitions(cfg["mlp"]["n_layers"], cfg["mlp"]["width"])
    return P.transformer_partitions(
        cfg["transformer"]["n_layers"], cfg["transformer"]["d_model"],
        cfg["transformer"]["d_model"] * cfg["transformer"]["mlp_ratio"])


def capture_with_oom_backoff(model, eval_x, eval_y, microbatch, device):
    mb = microbatch
    while mb >= 1:
        try:
            return capture_covariance_data(model, eval_x, eval_y, mb, device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if mb == 1:
                raise
            mb //= 2
            print(f"  OOM at microbatch {mb*2}; retrying at {mb}")
    raise RuntimeError("microbatch fell below 1")


def probe_one_model(model, model_name, seed, eval_x, eval_y, cfg, device):
    """Return a list of raw_sqs rows for one trained model."""
    acts, grads = capture_with_oom_backoff(
        model, eval_x, eval_y, cfg["eval"]["microbatch"], device)
    naturals = natural_partitions_for(
        "mlp" if "mlp" in model_name else "transformer", cfg)
    rows = []
    for cov_type, data in (("activation", acts), ("gradient", grads)):
        for pi, part in enumerate(naturals):
            cov = union_covariance(data, part["blocks"])
            nat = evaluate_partition(cov, part)
            rows.append(dict(model=model_name, seed=seed, partition=part["kind"],
                             partition_type="natural", covariance_type=cov_type, **nat))
            perms = P.random_perms(part, cfg["n_random_partitions"],
                                   seed=cfg["partition_seed"] + pi)
            for r, perm in enumerate(perms):
                res = evaluate_partition(cov, part, perm=perm)
                rows.append(dict(model=model_name, seed=seed,
                                 partition=f"{part['kind']}_rand{r:02d}",
                                 partition_type="random", covariance_type=cov_type, **res))
    return rows


def write_summary(df, out_dir):
    g = (df.groupby(["model", "covariance_type", "partition_type"])["SQS"]
           .agg(["mean", "std"]).reset_index()
           .rename(columns={"mean": "mean_SQS", "std": "std_SQS"}))
    # natural-vs-random ratio per (model, covariance_type)
    ratios = []
    for (model, cov), sub in df.groupby(["model", "covariance_type"]):
        mn = sub[sub.partition_type == "natural"]["SQS"].mean()
        mr = sub[sub.partition_type == "random"]["SQS"].mean()
        ratios.append(dict(model=model, covariance_type=cov,
                           natural_mean=mn, random_mean=mr,
                           ratio=(mn / mr if mr != 0 else float("nan"))))
    g.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    rdf = pd.DataFrame(ratios)
    rdf.to_csv(os.path.join(out_dir, "summary_ratios.csv"), index=False)
    return g, rdf


def write_decision(df, cfg, out_dir):
    thr = cfg["decision"]["sqs_pass_threshold"]
    ratio_thr = cfg["decision"]["ratio_threshold"]
    lines = ["E0 DECISION (pre-registered rule)",
             "PASS if: any natural partition SQS >= %.2f (gradient-based)" % thr,
             "         AND mean natural SQS >= %.1fx mean random SQS" % ratio_thr,
             ""]
    for model, sub in df[df.covariance_type == "gradient"].groupby("model"):
        nat = sub[sub.partition_type == "natural"]["SQS"]
        rnd = sub[sub.partition_type == "random"]["SQS"]
        cond_any = bool((nat >= thr).any())
        cond_ratio = bool(nat.mean() >= ratio_thr * rnd.mean())
        verdict = "PASS" if (cond_any and cond_ratio) else "FAIL"
        lines += [
            f"[{model}] {verdict}",
            f"  max natural SQS (gradient)      = {nat.max():.4f}  (>= {thr}? {cond_any})",
            f"  mean natural SQS (gradient)     = {nat.mean():.4f}",
            f"  mean random  SQS (gradient)     = {rnd.mean():.4f}",
            f"  natural >= {ratio_thr}x random ?         = {cond_ratio}",
            "",
        ]
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "decision.txt"), "w") as f:
        f.write(text + "\n")
    return text


def make_plots(df, out_dir):
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    grad = df[df.covariance_type == "gradient"]
    for model, sub in grad.groupby("model"):
        nat = (sub[sub.partition_type == "natural"]
               .groupby("partition")["SQS"].mean().sort_index())
        rnd = sub[sub.partition_type == "random"]["SQS"].values
        fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(nat)), 4))
        ax.bar(range(len(nat)), nat.values, label="natural SQS (mean over seeds)")
        # random-null distribution as a horizontal band + mean line
        if len(rnd):
            ax.axhline(rnd.mean(), linestyle="--", label="random-null mean")
            ax.fill_between(range(len(nat)),
                            np.percentile(rnd, 5), np.percentile(rnd, 95),
                            alpha=0.2, label="random-null 5-95%")
        ax.set_xticks(range(len(nat)))
        ax.set_xticklabels(nat.index, rotation=90)
        ax.set_ylabel("SQS (gradient covariance)")
        ax.set_title(f"{model}: natural vs random-null SQS")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, f"{model}.png"), dpi=120)
        plt.close(fig)


def run_experiment(model_kinds, with_bottleneck, cfg_path, label):
    """model_kinds: list of 'transformer' / 'mlp' to train and probe."""
    step_zero_cuda_check()
    cfg = load_config(cfg_path)
    device = torch.device("cuda")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{label}"
    out_dir = os.path.join(cfg["paths"]["results_root"], stamp)
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    print(f"Writing results to {out_dir}")

    tr_x, tr_y, _, _ = tasks.make_dataset(
        cfg["task"]["modulus"], cfg["task"]["train_frac"], cfg["data_seed"])
    eval_x, eval_y = tasks.make_eval_batch(
        cfg["task"]["modulus"], cfg["eval"]["n_examples"], cfg["eval_batch_seed"])

    all_rows = []
    for kind in model_kinds:
        for seed in cfg["model_seeds"]:
            model_name = f"{label}_{kind}" if with_bottleneck else kind
            print(f"--- training {model_name} seed={seed} ---")
            if kind == "mlp":
                model = build_mlp(cfg, seed)
            else:
                model = build_transformer(cfg, seed, with_bottleneck)
            info = train_model(model, tr_x, tr_y, cfg, device)
            print(f"  train_acc={info['train_acc']:.4f} steps={info['steps']} "
                  f"stop={info['stop_reason']}")
            if info["stop_reason"] == "time_limit":
                print(f"  STOP: {model_name} seed={seed} hit the {cfg['train']['time_limit_min']}"
                      f"-min limit at train_acc={info['train_acc']:.4f}. Reporting and halting.")
                sys.exit(2)
            torch.save(model.state_dict(),
                       os.path.join(out_dir, "checkpoints", f"{model_name}_seed{seed}.pt"))
            all_rows.extend(
                probe_one_model(model, model_name, seed, eval_x, eval_y, cfg, device))

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(out_dir, "raw_sqs.csv"), index=False)
    summary, ratios = write_summary(df, out_dir)
    decision = write_decision(df, cfg, out_dir)
    make_plots(df, out_dir)

    print("\n===== summary.csv =====")
    print(summary.to_string(index=False))
    print("\n===== ratios =====")
    print(ratios.to_string(index=False))
    print("\n===== decision.txt =====")
    print(decision)
    print(f"\nAll outputs in: {out_dir}")
    return out_dir


if __name__ == "__main__":
    cfg_path = os.path.join(REPO, "configs", "e0_default.yaml")
    run_experiment(["transformer", "mlp"], with_bottleneck=False,
                   cfg_path=cfg_path, label="e0a")
