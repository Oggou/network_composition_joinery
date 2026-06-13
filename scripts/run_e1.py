#!/usr/bin/env python3
"""E1 Port-Format Experiment: parts -> monolith -> compose -> report.

Run from the repo root:
    python scripts/run_e1.py --smoke    # arm A, seed 0 only; report and stop
    python scripts/run_e1.py            # full grid
"""

import os
import sys
import math
import argparse
import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

import time
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tasks_e1
from ports import make_port
from parts import (PartL, PartR, build_monolith,
                   train_shared_autoencoder, apply_shared_init)
from compose import make_glue, composed_accuracy, calibrate, ComposedModel
from align import linear_cka, matching_accuracy
from probe import capture_covariance_data, union_covariance, evaluate_partition
from train import set_seed


def step_zero_cuda_check():
    if not torch.cuda.is_available():
        print("STEP ZERO FAILED: torch.cuda.is_available() is False. Stopping.")
        sys.exit(1)
    print(f"STEP ZERO OK: CUDA device = {torch.cuda.get_device_name(0)}")


def load_config():
    with open(os.path.join(REPO, "configs", "e1_default.yaml")) as f:
        return yaml.safe_load(f)


def n_params(module):
    return sum(p.numel() for p in module.parameters())


# --------------------------------------------------------------------------- #
# Generic full-batch trainer with periodic stop checks on TEST accuracy.
# --------------------------------------------------------------------------- #
def train_loop(module, train_step, eval_accs, target_test, cfg, device, label):
    tc = cfg["train"]
    opt = torch.optim.AdamW([p for p in module.parameters() if p.requires_grad],
                            lr=tc["lr"], weight_decay=tc["weight_decay"])
    deadline = time.time() + tc["time_limit_min"] * 60
    every = tc["acc_every"]
    tr_acc = te_acc = 0.0
    reason = "max_steps"
    for step in range(1, tc["max_steps"] + 1):
        module.train()
        opt.zero_grad()
        loss = train_step()
        if not torch.isfinite(loss):
            print(f"NaN/Inf loss in {label} at step {step}. Stopping.")
            sys.exit(3)
        loss.backward()
        opt.step()
        if step % every == 0 or step == tc["max_steps"]:
            module.eval()
            with torch.no_grad():
                tr_acc, te_acc = eval_accs()
            if te_acc >= target_test:
                reason = "target_test"
                break
            if time.time() > deadline:
                reason = "time_limit"
                break
    module.eval()
    return {"train_acc": tr_acc, "test_acc": te_acc, "steps": step, "stop_reason": reason}


def tag_model(info, cfg):
    if info["test_acc"] >= cfg["train"]["target_test_acc"]:
        return "grokked"
    if info["train_acc"] >= cfg["train"]["target_train_acc"]:
        return "memorized"
    return "nonconvergent"


def train_part_l(L, data, cfg, device):
    tx, tf = data["train_x"].to(device), data["train_f"].to(device)
    ex, ef = data["eval_x"].to(device), data["eval_f"].to(device)
    train_step = lambda: F.cross_entropy(L(tx), tf)
    def eval_accs():
        tr = (L(tx).argmax(1) == tf).float().mean().item()
        te = (L(ex).argmax(1) == ef).float().mean().item()
        return tr, te
    info = train_loop(L, train_step, eval_accs, cfg["train"]["target_test_acc"],
                      cfg, device, "PartL")
    info["tag"] = tag_model(info, cfg)
    return info


def train_part_r(R, c_all, g_all, cfg, device):
    c_all, g_all = c_all.to(device), g_all.to(device)
    train_step = lambda: F.cross_entropy(R(c_all), g_all)
    def eval_accs():
        a = (R(c_all).argmax(1) == g_all).float().mean().item()
        return a, a            # no split -> test == train
    info = train_loop(R, train_step, eval_accs, cfg["train"]["target_test_acc"],
                      cfg, device, "PartR")
    info["tag"] = "exempt"     # A1: R is exempt from grokked tagging
    return info


def train_monolith(M, data, cfg, device):
    tx, th = data["train_x"].to(device), data["train_h"].to(device)
    ex, eh = data["eval_x"].to(device), data["eval_h"].to(device)
    train_step = lambda: F.cross_entropy(M(tx), th)
    def eval_accs():
        tr = (M(tx).argmax(1) == th).float().mean().item()
        te = (M(ex).argmax(1) == eh).float().mean().item()
        return tr, te
    info = train_loop(M, train_step, eval_accs, cfg["train"]["target_test_acc"],
                      cfg, device, "Monolith")
    info["tag"] = tag_model(info, cfg)
    return info


# --------------------------------------------------------------------------- #
# Alignment codebooks and seam SQS.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def value_codebooks(L, R, data, p, device):
    L.eval(); R.eval()
    zL = L.boundary(data["train_x"].to(device)).cpu().numpy()
    f = data["train_f"].numpy()
    d_b = zL.shape[1]
    ZL = np.zeros((p, d_b))
    for v in range(p):
        mask = f == v
        if mask.any():
            ZL[v] = zL[mask].mean(axis=0)
    c = torch.arange(p, device=device)
    ZR = R.encode(c).cpu().numpy()
    return ZL, ZR


def seam_sqs_gradient(L, R, glue, probe_x, probe_h, cfg, device):
    composed = ComposedModel(L, R, glue).to(device)
    _, grads = capture_covariance_data(
        composed, probe_x, probe_h, cfg["probe"]["microbatch"], device)
    cov = union_covariance(grads, ["z_L", "r_hidden"])
    part = {"blocks": ["z_L", "r_hidden"], "n1": grads["z_L"].shape[1],
            "n2": grads["r_hidden"].shape[1]}
    return evaluate_partition(cov, part)["SQS"]


# --------------------------------------------------------------------------- #
# One arm/seed: train parts, compose, measure.
# --------------------------------------------------------------------------- #
def run_arm_seed(arm, seed, data, c_all, g_all, calib, probe_x, probe_h,
                 shared, cfg, device):
    set_seed(seed)
    d_b = cfg["boundary"]["d_b"]
    L = PartL(cfg, make_port(arm, cfg)).to(device)
    R = PartR(cfg, make_port(arm, cfg)).to(device)
    if arm == "Bp":
        codes, decoder = shared
        apply_shared_init(L, R, codes.to(device), decoder.to(device))

    l_info = train_part_l(L, data, cfg, device)
    r_info = train_part_r(R, c_all, g_all, cfg, device)
    print(f"  [{arm} s{seed}] L: test={l_info['test_acc']:.3f} tag={l_info['tag']} "
          f"steps={l_info['steps']} | R: acc={r_info['test_acc']:.3f}")

    glue = make_glue(arm, d_b)
    zero_acc = composed_accuracy(L, R, None, data["eval_x"], data["eval_h"], device)
    cal = calibrate(L, R, glue, calib[0], calib[1],
                    data["eval_x"], data["eval_h"], cfg, device, seed)
    stitch_cost = cal["glue_params"] * cal["steps_to_95"]

    ZL, ZR = value_codebooks(L, R, data, cfg["task"]["modulus"], device)
    cka = linear_cka(ZL, ZR)
    match = matching_accuracy(ZL, ZR)
    sqs = seam_sqs_gradient(L, R, glue, probe_x, probe_h, cfg, device)

    flag_hack = (cal["with_glue_acc"] >= 0.9) and (match < 0.5)
    return {
        "arm": arm, "seed": seed,
        "L_train_acc": l_info["train_acc"], "L_test_acc": l_info["test_acc"],
        "L_tag": l_info["tag"], "L_steps": l_info["steps"],
        "R_acc": r_info["test_acc"],
        "zero_glue_acc": zero_acc, "with_glue_acc": cal["with_glue_acc"],
        "glue_params": cal["glue_params"], "steps_to_95": cal["steps_to_95"],
        "stitch_cost": stitch_cost, "cka": cka, "matching_acc": match,
        "seam_sqs_grad": sqs, "interface_hacking": flag_hack,
        "n_params_L": n_params(L), "n_params_R": n_params(R),
    }


# --------------------------------------------------------------------------- #
# Decision / reporting.
# --------------------------------------------------------------------------- #
def grokked_subset(df):
    return df[df["L_tag"] == "grokked"]


def arm_acc(df, arm):
    return df[df["arm"] == arm]["with_glue_acc"].values


def arm_cost(df, arm):
    return df[df["arm"] == arm]["stitch_cost"].values


def pooled_std(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return math.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)


def write_decision(df_parts, mono_df, cfg, out_dir, param_note):
    dc = cfg["decision"]
    gk = grokked_subset(df_parts)
    lines = ["E1 DECISION (pre-registered; numbers verbatim)", ""]
    lines.append(param_note)
    lines.append("")
    if gk.empty:
        lines.append("NO grokked Part-L models; decision rules cannot be evaluated "
                     "on grokked-only data. Reporting all groups in summary.csv.")
        text = "\n".join(lines)
        open(os.path.join(out_dir, "decision.txt"), "w").write(text + "\n")
        return text

    means = {a: (arm_acc(gk, a).mean() if len(arm_acc(gk, a)) else float("nan"))
             for a in cfg["arms"]}
    costs = {a: (arm_cost(gk, a).mean() if len(arm_cost(gk, a)) else float("nan"))
             for a in cfg["arms"]}
    for a in cfg["arms"]:
        lines.append(f"  arm {a}: mean with-glue acc (grokked) = {means[a]:.4f}  "
                     f"mean stitch cost = {costs[a]:.1f}  (n={len(arm_acc(gk,a))})")
    lines.append("")

    # C vs A
    cA = (means["C"] >= means["A"] and costs["C"] <= dc["c_vs_a_cost_frac"] * costs["A"]) \
        or (means["C"] > means["A"] and costs["C"] <= costs["A"])
    lines.append(f"  C vs A: {'PASS' if cA else 'FAIL'}")

    # C vs B and C vs B'
    def c_vs(other):
        ac, ao = arm_acc(gk, "C"), arm_acc(gk, other)
        ps = pooled_std(ac, ao)
        diff = np.mean(ac) - np.mean(ao)
        rule1 = (not math.isnan(ps)) and diff >= dc["c_vs_b_sigma"] * ps
        rule2 = (not math.isnan(ps)) and abs(diff) < ps and \
            costs["C"] <= dc["c_vs_b_cost_frac"] * costs[other]
        return (rule1 or rule2), diff, ps
    cB, dB, psB = c_vs("B")
    cBp, dBp, psBp = c_vs("Bp")
    lines.append(f"  C vs B : {'PASS' if cB else 'FAIL'}  (mean diff={dB:.4f}, pooled std={psB:.4f})")
    lines.append(f"  C vs B': {'PASS' if cBp else 'FAIL'}  (mean diff={dBp:.4f}, pooled std={psBp:.4f})")
    lines.append("")

    # RR bands (paired by seed with grokked monoliths)
    mono_grok = mono_df[mono_df["tag"] == "grokked"].set_index("seed")["acc"]
    lines.append("  Retention Ratio (with-glue acc / monolith acc, grokked pairs):")
    for a in cfg["arms"]:
        sub = gk[gk["arm"] == a]
        rr = [r["with_glue_acc"] / mono_grok[r["seed"]]
              for _, r in sub.iterrows() if r["seed"] in mono_grok.index]
        if rr:
            m = np.mean(rr)
            band = ("strong" if m >= dc["rr_strong"] else "viable" if m >= dc["rr_viable"]
                    else "marginal" if m >= dc["rr_marginal"] else "fail")
            lines.append(f"    arm {a}: RR mean={m:.4f} std={np.std(rr):.4f} "
                         f"(n={len(rr)}) -> {band}")
        else:
            lines.append(f"    arm {a}: no grokked L+monolith seed pairs")
    lines.append("")

    # Interface-hacking flags
    for a in cfg["arms"]:
        sub = gk[gk["arm"] == a]
        flagged = sub[sub["interface_hacking"]]
        if len(flagged):
            lines.append(f"  INTERFACE-HACKING FLAG arm {a}: seeds "
                         f"{list(flagged['seed'])} (acc>=0.9 but matching<0.5)")
    lines.append("")

    # Interpretation line
    ps_ac = pooled_std(arm_acc(gk, "A"), arm_acc(gk, "C"))
    accs = [means[a] for a in cfg["arms"] if not math.isnan(means[a])]
    spread = (max(accs) - min(accs)) if accs else 0.0
    if not math.isnan(ps_ac) and means["A"] > means["C"] + ps_ac:
        interp = "A > C: port constraint actively hurts"
    elif not math.isnan(ps_ac) and spread < ps_ac:
        interp = "A ~ B ~ B' ~ C: structured boundaries buy nothing at this scale"
    elif cB and cBp and means["C"] > means["A"]:
        interp = "C>B,B'>A: phase validated"
    else:
        interp = "B or B' ~ C > A: canonicalization is the active ingredient"
    lines.append(f"  INTERPRETATION: {interp}")

    text = "\n".join(lines)
    open(os.path.join(out_dir, "decision.txt"), "w").write(text + "\n")
    return text


def make_plots(df_parts, mono_df, cfg, out_dir):
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    arms = cfg["arms"]
    mono_mean = mono_df["acc"].mean()

    # zero-glue vs with-glue vs monolith
    fig, ax = plt.subplots(figsize=(8, 4))
    z = [df_parts[df_parts.arm == a]["zero_glue_acc"].mean() for a in arms]
    w = [df_parts[df_parts.arm == a]["with_glue_acc"].mean() for a in arms]
    xs = np.arange(len(arms))
    ax.bar(xs - 0.2, z, 0.4, label="zero-glue")
    ax.bar(xs + 0.2, w, 0.4, label="with-glue")
    ax.axhline(mono_mean, linestyle="--", label="monolith mean")
    ax.set_xticks(xs); ax.set_xticklabels(arms)
    ax.set_ylabel("composed eval accuracy"); ax.set_title("E1: composition by arm")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "composed_accuracy.png"), dpi=120); plt.close(fig)

    # RR chart
    fig, ax = plt.subplots(figsize=(8, 4))
    rr = [df_parts[df_parts.arm == a]["with_glue_acc"].mean() / mono_mean for a in arms]
    ax.bar(arms, rr)
    for y, name in [(cfg["decision"]["rr_strong"], "strong"),
                    (cfg["decision"]["rr_viable"], "viable"),
                    (cfg["decision"]["rr_marginal"], "marginal")]:
        ax.axhline(y, linestyle=":", label=f"{name} ({y})")
    ax.set_ylabel("Retention Ratio"); ax.set_title("E1: RR by arm")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "retention_ratio.png"), dpi=120); plt.close(fig)

    # alignment scatter: CKA vs matching accuracy
    fig, ax = plt.subplots(figsize=(6, 6))
    for a in arms:
        sub = df_parts[df_parts.arm == a]
        ax.scatter(sub["cka"], sub["matching_acc"], label=a)
    ax.set_xlabel("linear CKA"); ax.set_ylabel("matching accuracy")
    ax.set_title("E1: alignment (CKA vs matching)"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "alignment.png"), dpi=120); plt.close(fig)


# --------------------------------------------------------------------------- #
def build_data(cfg):
    p = cfg["task"]["modulus"]
    data = tasks_e1.make_pairs(p, cfg["task"]["train_frac"], cfg["data_seed"])
    c_all, g_all = tasks_e1.make_g_dataset(p)
    calib = tasks_e1.make_calibration(data, cfg["calibration"]["k_pairs"], cfg["calib_seed"])
    probe_x, probe_h = tasks_e1.make_probe_batch(data, cfg["probe"]["n_examples"], cfg["eval_seed"])
    return data, c_all, g_all, calib, probe_x, probe_h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="arm A seed 0 + monolith seed 0 only; report and stop")
    args = ap.parse_args()

    step_zero_cuda_check()
    cfg = load_config()
    device = torch.device("cuda")
    data, c_all, g_all, calib, probe_x, probe_h = build_data(cfg)

    # Shared autoencoder for B' (skip in pure-A smoke).
    shared = None
    if not args.smoke:
        print("Training shared autoencoder for Arm B' ...")
        shared = train_shared_autoencoder(cfg, device)

    if args.smoke:
        print("=== SMOKE: arm A, seed 0 ===")
        row = run_arm_seed("A", 0, data, c_all, g_all, calib, probe_x, probe_h,
                           shared, cfg, device)
        set_seed(0)
        M = build_monolith(cfg).to(device)
        m_info = train_monolith(M, data, cfg, device)
        print("\n--- smoke numbers ---")
        for k, v in row.items():
            print(f"  {k}: {v}")
        print(f"  monolith: acc={m_info['test_acc']:.4f} tag={m_info['tag']} "
              f"steps={m_info['steps']}")
        print(f"  L+R params = {row['n_params_L'] + row['n_params_R']}, "
              f"monolith params = {n_params(M)}")
        print("\nSMOKE COMPLETE - review before launching the full grid.")
        return

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(cfg["paths"]["results_root"], stamp)
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    print(f"Writing results to {out_dir}")

    rows = []
    for arm in cfg["arms"]:
        for seed in cfg["arm_seeds"]:
            print(f"--- arm {arm} seed {seed} ---")
            rows.append(run_arm_seed(arm, seed, data, c_all, g_all, calib,
                                     probe_x, probe_h, shared, cfg, device))
    mono_rows = []
    for seed in cfg["monolith_seeds"]:
        print(f"--- monolith seed {seed} ---")
        set_seed(seed)
        M = build_monolith(cfg).to(device)
        info = train_monolith(M, data, cfg, device)
        torch.save(M.state_dict(), os.path.join(out_dir, "checkpoints", f"monolith_s{seed}.pt"))
        mono_rows.append({"seed": seed, "acc": info["test_acc"], "tag": info["tag"],
                          "steps": info["steps"], "n_params": n_params(M)})

    df = pd.DataFrame(rows)
    mono_df = pd.DataFrame(mono_rows)
    df.to_csv(os.path.join(out_dir, "raw_e1.csv"), index=False)
    mono_df.to_csv(os.path.join(out_dir, "monolith.csv"), index=False)

    summ = (df.groupby("arm")[["zero_glue_acc", "with_glue_acc", "stitch_cost",
                               "cka", "matching_acc", "seam_sqs_grad"]]
              .agg(["mean", "std"]))
    summ.to_csv(os.path.join(out_dir, "summary.csv"))

    lr_params = int(df["n_params_L"].iloc[0] + df["n_params_R"].iloc[0])
    mono_params = int(mono_df["n_params"].iloc[0])
    delta = 100.0 * (mono_params - lr_params) / lr_params
    param_note = (f"Param counts: L+R = {lr_params}, monolith = {mono_params} "
                  f"(monolith is {delta:+.1f}% vs L+R; spec target within +/-10%).")
    decision = write_decision(df, mono_df, cfg, out_dir, param_note)
    make_plots(df, mono_df, cfg, out_dir)

    print("\n===== summary.csv =====")
    print(summ.to_string())
    print("\n===== alignment (per arm mean) =====")
    print(df.groupby("arm")[["with_glue_acc", "cka", "matching_acc",
                             "interface_hacking"]].mean().to_string())
    print("\n===== decision.txt =====")
    print(decision)
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
