"""``python -m focus_lstm.run download|build|train|evaluate|all``"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch
import yaml

from . import data, evaluate, model as M

ROOT = Path(__file__).resolve().parents[2]


def load_split(man: pd.DataFrame, work: Path, split: str, fs: int) -> np.ndarray:
    out = []
    for pid, g in man[man.split == split].groupby("participant", sort=True):
        out.append(np.load(work / f"{pid}.npz")[f"x{fs}"][g.row.to_numpy()])
    return np.concatenate(out)


def tables(results: Path):
    labels = pd.read_csv(results / "labels.csv.gz")
    man = labels[labels.row >= 0].sort_values(["participant", "row"]).reset_index(drop=True)
    return man


def do_train(cfg, work, results, device):
    man = tables(results)
    fs = cfg["dataset"]["native_fs"]                      # training uses 160 Hz only
    x_tr, x_va = load_split(man, work, "train", fs), load_split(man, work, "val", fs)
    y_tr, y_va = (man[man.split == s].focus.to_numpy(np.float32) for s in ("train", "val"))
    mean, std = M.fit_scaler(x_tr)
    net, hist = M.train(M.prepare(x_tr, mean, std), y_tr, M.prepare(x_va, mean, std), y_va, cfg, device,
                        state_path=results / "train_state.pt")
    torch.save({"state": net.state_dict(), "mean": mean.tolist(), "std": std.tolist(), "model": cfg["model"],
                "train_fs": fs, "train_median_focus": float(np.median(y_tr)), "seed": cfg["seed"]},
               results / "checkpoint_160hz.pt")
    pd.DataFrame(hist).to_csv(results / "training_history.csv", index=False)


def do_evaluate(cfg, work, results, device):
    man = tables(results)
    ck_path = results / "checkpoint_160hz.pt"
    ck = torch.load(ck_path, map_location=device, weights_only=True)
    net = M.FocusLSTM(**ck["model"]).to(device)
    net.load_state_dict(ck["state"])
    pred = man[man.split == "test"][["participant", "recording", "window_id", "start_s", "focus"]].reset_index(drop=True)
    for fs in cfg["rates"]:                               # the same checkpoint and scaler at every rate
        pred[f"pred_{fs}"] = M.predict(net, M.prepare(load_split(man, work, "test", fs), ck["mean"], ck["std"]))
    pred["pred_median"] = ck["train_median_focus"]
    pred.to_csv(results / "predictions_test.csv.gz", index=False, float_format="%.6g")
    table, per = evaluate.summarise(pred, cfg)
    table.to_csv(results / "metrics_by_rate.csv", index=False, float_format="%.6g")
    per.to_csv(results / "metrics_per_participant.csv", index=False, float_format="%.6g")
    evaluate.figures(pred, per, table, pd.read_csv(results / "training_history.csv"), cfg, results / "figures")
    env = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
           "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
           "checkpoint_sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest()}
    (results / "environment.json").write_text(json.dumps(env, indent=1))
    cols = ["rate", "windows", "participants", "MAE", "MAE_ci_low", "MAE_ci_high", "RMSE", "Pearson", "Spearman",
            "R2", "bias", "LoA_low", "LoA_high", "dMAE_vs_160", "dMAE_vs_160_ci_low", "dMAE_vs_160_ci_high",
            "mean_abs_pred_change_vs_160", "participant_MAE_mean", "participant_MAE_sd", "within_participant_Pearson_median"]
    print(table[cols].round(3).T.to_string())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["download", "build", "train", "evaluate", "all"])
    ap.add_argument("--config", default=str(ROOT / "config/experiment.yaml"))
    ap.add_argument("--raw", default=str(ROOT / "data_raw"))
    ap.add_argument("--work", default=str(ROOT / "data_work"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    lo, hi = cfg["dataset"]["participants"]
    subjects = list(range(lo, hi + 1))
    raw, work, results = Path(a.raw), Path(a.work), Path(a.results)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.step in ("download", "all"):
        data.download(cfg, raw, subjects)
    if a.step in ("build", "all"):
        data.build(cfg, raw, work, results, subjects)
    if a.step in ("train", "all"):
        do_train(cfg, work, results, device)
    if a.step in ("evaluate", "all"):
        do_evaluate(cfg, work, results, device)


if __name__ == "__main__":
    main()
