"""Additional compact LSTM (1 layer, 32 units) on the existing Experiment 3 windows, labels and split.

``python -m focus_lstm.compact --orig <original results> --out <new folder>``

Nothing in ``--orig`` is written. Windows are re-cut from the existing paired manifest (no screening, QC or
labelling), and the original checkpoint must reproduce its saved predictions before training starts.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from . import data, evaluate, model as M, run
from .data import edf, pp

ROOT = Path(__file__).resolve().parents[2]
COMPACT = {"hidden": 32, "layers": 1, "dropout": 0.2, "head": 32}


def fetch(man: pd.DataFrame, raw: Path, cfg: dict) -> None:
    """Only the task recordings named in the manifest. Fidelity is checked later via the original checkpoint."""
    def one(rid):
        dest = raw / f"{rid[:4]}/{rid}.edf"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data._get(cfg, f"{rid[:4]}/{rid}.edf"))
            tmp.replace(dest)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, man.recording.unique()))


def windows_for(g: pd.DataFrame, signal160: dict, rates: list[int], cfg: dict) -> dict:
    """Windows of one participant, in manifest ``row`` order. ``signal160``: recording -> raw 2 x samples."""
    g = g.sort_values("row")
    assert np.array_equal(g.row.to_numpy(), np.arange(len(g))), "manifest rows are not contiguous"
    out = {fs: [] for fs in rates}
    w = cfg["windowing"]
    for rid, r in g.groupby("recording", sort=False):
        ref = data.condition(signal160[rid], cfg)
        for fs in rates:
            cut = pp.cut_windows(data.to_rate(ref, fs, cfg), fs, r.start_s.to_numpy(float), w["length_s"])
            out[fs].append(pp.detrend_poly(cut, w["detrend_order"]).astype(np.float32))
    return {fs: np.concatenate(v) for fs, v in out.items()}


def rebuild(man: pd.DataFrame, raw: Path, work: Path, cfg: dict) -> None:
    from joblib import Parallel, delayed

    def one(pid, g):
        sig = {rid: edf.read_channels(raw / f"{pid}/{rid}.edf", cfg["dataset"]["channels"])[0]
               for rid in g.recording.unique()}
        rates = cfg["rates"] if g.split.iloc[0] == "test" else [cfg["dataset"]["native_fs"]]
        np.savez(work / f"{pid}.npz", **{f"x{fs}": a for fs, a in windows_for(g, sig, rates, cfg).items()})

    work.mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=-1)(delayed(one)(pid, g) for pid, g in man.groupby("participant"))


def load_model(path: Path, device: str):
    ck = torch.load(path, map_location=device, weights_only=True)
    net = M.FocusLSTM(**ck["model"]).to(device)
    net.load_state_dict(ck["state"])
    return net, ck


def predict_test(net, ck, man, work, cfg) -> pd.DataFrame:
    pred = man[man.split == "test"][["participant", "recording", "window_id", "start_s", "focus"]].reset_index(drop=True)
    for fs in cfg["rates"]:
        pred[f"pred_{fs}"] = M.predict(net, M.prepare(run.load_split(man, work, "test", fs), ck["mean"], ck["std"]))
    pred["pred_median"] = ck["train_median_focus"]
    return pred


def check_reproduces(pred: pd.DataFrame, saved: pd.DataFrame, cfg: dict, tol: float = 0.05) -> float:
    assert list(pred.window_id) == list(saved.window_id), "test windows or ordering differ"
    assert np.allclose(pred.focus, saved.focus, atol=1e-3), "Focus targets differ"
    diff = max(float(np.abs(pred[f"pred_{fs}"] - saved[f"pred_{fs}"]).max()) for fs in cfg["rates"])
    assert diff < tol, f"original predictions not reproduced (max difference {diff:.3f})"
    return diff


def fit_errors(net, ck, man, work, cfg) -> dict:
    """MAE of a selected checkpoint on its own training and validation windows (dropout off)."""
    fs, out = cfg["dataset"]["native_fs"], {}
    for s in ("train", "val"):
        p = M.predict(net, M.prepare(run.load_split(man, work, s, fs), ck["mean"], ck["std"]))
        out[s] = float(np.abs(p - man[man.split == s].focus.to_numpy()).mean())
    return out


def compare(orig: Path, out: Path, cfg: dict, fit: dict) -> None:
    tabs, pers, hists, preds = {}, {}, {}, {}
    for name, d, suf in (("original", orig, ""), ("compact", out, "_compact")):
        tabs[name] = pd.read_csv(d / f"metrics_by_rate{suf}.csv").astype({"rate": str}).set_index("rate")
        pers[name] = pd.read_csv(d / f"metrics_per_participant{suf}.csv").astype({"rate": str})
        hists[name] = pd.read_csv(d / f"training_history{suf}.csv")
        preds[name] = pd.read_csv(d / f"predictions_test{suf}.csv.gz")
    rates = [str(r) for r in cfg["rates"]]
    cols = ["MAE", "RMSE", "Pearson", "Spearman", "R2", "bias", "mean_abs_pred_change_vs_160",
            "participant_MAE_mean", "participant_MAE_sd", "within_participant_Pearson_median"]
    long = pd.concat({n: t.loc[rates + ["median"], cols] for n, t in tabs.items()}, names=["model", "rate"])
    long.to_csv(out / "comparison_by_rate.csv", float_format="%.6g")

    # paired participant bootstrap of compact minus original MAE
    a, b = preds["original"], preds["compact"]
    assert list(a.window_id) == list(b.window_id)
    groups = [np.flatnonzero(a.participant.to_numpy() == p) for p in sorted(a.participant.unique())]
    draws = np.random.default_rng(cfg["seed"]).integers(0, len(groups), (cfg["bootstrap"]["n"], len(groups)))
    cnt = np.array([len(i) for i in groups])
    rows = []
    for r in rates:
        d = (np.abs(b[f"pred_{r}"] - b.focus) - np.abs(a[f"pred_{r}"] - a.focus)).to_numpy()
        boot = np.array([d[i].sum() for i in groups])[draws].sum(1) / cnt[draws].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"rate": r, "compact_minus_original_MAE": d.mean(), "ci_low": lo, "ci_high": hi})
    pd.DataFrame(rows).to_csv(out / "comparison_paired_mae.csv", index=False, float_format="%.6g")

    summary = {}
    for n, h in hists.items():
        best = h.loc[h.val_mae.idxmin()]
        net = M.FocusLSTM(**(cfg["model"] if n == "original" else COMPACT))
        summary[n] = {"parameters": sum(p.numel() for p in net.parameters()), "best_epoch": int(best.epoch),
                      "best_val_mae": float(best.val_mae), "epochs_run": int(h.epoch.max()),
                      "checkpoint_train_mae": fit[n]["train"], "checkpoint_val_mae": fit[n]["val"],
                      "last_epoch_train_loss": float(h.train_loss.iloc[-1]), "last_epoch_val_loss": float(h.val_loss.iloc[-1])}
    (out / "comparison_summary.json").write_text(json.dumps(summary, indent=1))

    figs = out / "figures"
    figs.mkdir(exist_ok=True)

    def save(fig, name):
        fig.tight_layout(); fig.savefig(figs / name, dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for x, (n, h) in zip(ax, hists.items()):
        x.plot(h.epoch, h.train_loss, label="train"); x.plot(h.epoch, h.val_loss, label="validation")
        x.set(title=n, xlabel="epoch", ylabel="Huber loss"); x.legend()
    save(fig, "compare1_learning_curves.png")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    pos = np.arange(len(rates))
    for k, (n, t) in enumerate(tabs.items()):
        ax[0].bar(pos + 0.4 * k - 0.2, t.loc[rates, "MAE"], 0.4, label=n)
        ax[1].bar(pos + 0.4 * k - 0.2, t.loc[rates, "mean_abs_pred_change_vs_160"], 0.4, label=n)
    ax[0].axhline(tabs["original"].loc["median", "MAE"], color="k", ls="--", label="constant guess")
    for x, title in zip(ax, ("MAE", "mean prediction change vs 160 Hz")):
        x.set_xticks(pos, rates); x.set(title=title, xlabel="Hz"); x.legend()
    save(fig, "compare2_mae_and_stability.png")
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for x, r in zip(ax.flat, rates):
        for n, p in pers.items():
            q = p[p.rate == r]
            x.plot(q.participant, q.MAE, "o-", label=n)
        x.set(title=f"{r} Hz", ylabel="MAE"); x.tick_params(axis="x", rotation=90); x.legend()
    save(fig, "compare3_per_participant_mae.png")
    print(long.round(3).to_string()); print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(json.dumps(summary, indent=1))


def hashes(d: Path) -> dict:
    """Every original result file (the compact folder and large helper files are not part of that set)."""
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.iterdir())
            if f.is_file() and f.suffix not in (".zip", ".gz_tmp")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default=str(ROOT / "data_raw")); ap.add_argument("--work", default=str(ROOT / "data_work_compact"))
    a = ap.parse_args(argv)
    orig, out, raw, work = Path(a.orig), Path(a.out), Path(a.raw), Path(a.work)
    assert out.resolve() != orig.resolve(), "--out must differ from the original results folder"
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "config/experiment.yaml").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    before = hashes(orig)
    man = run.tables(orig)                                   # existing labels, rows and split
    fetch(man, raw, cfg); print("recordings ready", flush=True)
    rebuild(man, raw, work, cfg); print("windows rebuilt", flush=True)

    old, old_ck = load_model(orig / "checkpoint_160hz.pt", device)
    saved = pd.read_csv(orig / "predictions_test.csv.gz")
    diff = check_reproduces(predict_test(old, old_ck, man, work, cfg), saved, cfg)
    print(f"original checkpoint reproduces its saved predictions (max difference {diff:.5f})", flush=True)

    fs = cfg["dataset"]["native_fs"]
    x_tr, x_va = run.load_split(man, work, "train", fs), run.load_split(man, work, "val", fs)
    y_tr, y_va = (man[man.split == s].focus.to_numpy(np.float32) for s in ("train", "val"))
    mean, std = M.fit_scaler(x_tr)
    assert np.allclose(mean, old_ck["mean"], atol=1e-4) and np.allclose(std, old_ck["std"], atol=1e-4)
    c = copy.deepcopy(cfg); c["model"] = dict(COMPACT)
    net, hist = M.train(M.prepare(x_tr, mean, std), y_tr, M.prepare(x_va, mean, std), y_va, c, device,
                        state_path=str(out / "train_state.pt"))      # history goes to --out, never --orig
    pd.DataFrame(hist).to_csv(out / "training_history_compact.csv", index=False)
    (out / "training_history.csv").unlink(missing_ok=True)
    ck_path = out / "checkpoint_compact_160hz.pt"
    torch.save({"state": net.state_dict(), "mean": mean.tolist(), "std": std.tolist(), "model": COMPACT,
                "train_fs": fs, "train_median_focus": float(np.median(y_tr)), "seed": cfg["seed"]}, ck_path)

    net, ck = load_model(ck_path, device)
    pred = predict_test(net, ck, man, work, cfg)
    pred.to_csv(out / "predictions_test_compact.csv.gz", index=False, float_format="%.6g")
    table, per = evaluate.summarise(pred, cfg)
    table.to_csv(out / "metrics_by_rate_compact.csv", index=False, float_format="%.6g")
    per.to_csv(out / "metrics_per_participant_compact.csv", index=False, float_format="%.6g")
    evaluate.figures(pred, per, table, pd.DataFrame(hist), cfg, out / "figures")
    compare(orig, out, cfg, {"original": fit_errors(old, old_ck, man, work, cfg),
                             "compact": fit_errors(net, ck, man, work, cfg)})
    assert hashes(orig) == before, "an original result file changed"
    print("original result files unchanged:", len(before))


if __name__ == "__main__":
    main()
