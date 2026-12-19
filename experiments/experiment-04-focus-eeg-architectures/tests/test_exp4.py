import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from focus_eeg import models as M, stats, train as T  # noqa: E402
from focus_eeg.data import Bundle, c3, ev3, load_cfg, m3  # noqa: E402

CFG0 = load_cfg()
RATES = [160, 100, 80, 320]


# ------------------------------------------------------------------ architectures
@pytest.mark.parametrize("arch,fixed,la", [("EEGNet", 1457, 1153), ("ShallowFBCSPNet", 5801, 4361), ("Deep4Net", 265376, 264976)])
def test_parameter_counts_match_audit(arch, fixed, la):
    assert M.n_params(M.FocusNet(arch, "fixed")) == fixed
    assert M.n_params(M.FocusNet(arch, "LA")) == la


@pytest.mark.parametrize("arch", ["EEGNet", "ShallowFBCSPNet"])
def test_length_agnostic_head_accepts_every_rate_and_fixed_head_does_not(arch):
    la, fx = M.FocusNet(arch, "LA").eval(), M.FocusNet(arch, "fixed").eval()
    for t in (640, 400, 320, 1280):
        y = la(torch.randn(3, 2, t))
        assert y.shape == (3,) and ((y > 0) & (y < 100)).all()
    assert fx(torch.randn(3, 2, 640)).shape == (3,)
    with pytest.raises(Exception):
        fx(torch.randn(3, 2, 400))


def test_deep4_cannot_process_short_windows_even_with_la_head():
    net = M.FocusNet("Deep4Net", "LA").eval()
    assert net(torch.randn(2, 2, 1280)).shape == (2,)
    with pytest.raises(Exception):
        net(torch.randn(2, 2, 320))


def test_paired_net_shapes_and_rate_agnostic():
    net = M.PairedNet("EEGNet", 8, 16).eval()
    for t in (640, 320, 1280):
        e = net.embed(torch.randn(5, 2, t))
        assert e.shape == (5, 8) and net(torch.randn(5, 2, t), e).shape == (5,)


def test_training_budget_is_inherited_from_experiment3():
    import yaml
    c = yaml.safe_load((ROOT.parent / "experiment-03-focus-lstm-cross-rate/config/experiment.yaml").read_text())
    assert CFG0["train"] == c["train"] and CFG0["split"] == c["split"] and CFG0["windowing"] == c["windowing"]
    assert CFG0["rates"] == c["rates"] and CFG0["seed"] == c["seed"]


def test_paired_bootstrap_sign_and_participant_resampling():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(10), 20); y = rng.uniform(0, 100, 200)
    r = stats.paired_mae_diff(y, y + 1, y + 5, g, 300, 0)
    assert r["diff"] == pytest.approx(-4) and r["ci_high"] < 0


# ------------------------------------------------------------------ synthetic end-to-end
def make_world(tmp: Path):
    """Tiny stand-in for the Experiment 3 results folder and window cache (4 train, 2 val, 2 test participants)."""
    rng = np.random.default_rng(1)
    res, work = tmp / "exp3", tmp / "work"
    (res / "compact").mkdir(parents=True); work.mkdir()
    split = {**{f"S{i:03d}": "train" for i in range(1, 5)}, **{f"S{i:03d}": "val" for i in (5, 6)}, **{f"S{i:03d}": "test" for i in (7, 8)}}
    rows = []
    for p, s in split.items():
        n, gain = 24, rng.uniform(0.7, 1.5)
        amp = rng.uniform(0.5, 2.0, n)
        shp = {160: 640} if s != "test" else {160: 640, 100: 400, 80: 320, 320: 1280}
        arr = {f"x{fs}": (rng.normal(0, 1, (n, 2, t)) * amp[:, None, None] * gain).astype(np.float32) for fs, t in shp.items()}
        np.savez(work / f"{p}.npz", **arr)
        np.savez(work / f"{p}_base.npz", **{f"x{fs}": (rng.normal(0, 1, (8, 2, t)) * gain).astype(np.float32) for fs, t in shp.items()})
        for i in range(n):
            rows.append({"participant": p, "recording": f"{p}R03", "window_id": f"{p}R03_{i:03d}", "start_s": 2.0 * i,
                         "focus": float(np.clip(50 + 30 * np.log(amp[i]), 0, 100)), "qc_status": "ok", "row": i, "split": s})
    pd.DataFrame(rows).to_csv(res / "labels.csv.gz", index=False)
    cfg = copy.deepcopy(CFG0)
    cfg["train"] = {**cfg["train"], "max_epochs": 2, "patience": 2, "batch": 32}
    cfg.update(lr_grid=[0.001], extra_seeds=[7], selection={**cfg["selection"], "bootstrap_n": 50}, bootstrap={"n": 50},
               exp3_results_path=str(res))
    for name, hid, lay in (("checkpoint_160hz.pt", 8, 1), ("compact/checkpoint_compact_160hz.pt", 4, 1)):
        net = m3.FocusLSTM(hidden=hid, layers=lay, dropout=0.0, head=4)
        torch.save({"state": net.state_dict(), "mean": [0.0, 0.0], "std": [1.0, 1.0], "model": dict(hidden=hid, layers=lay, dropout=0.0, head=4),
                    "train_fs": 160, "train_median_focus": 48.0, "seed": 1}, res / name)
    return cfg, Bundle(res, work, cfg), res


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("w"))


def test_test_windows_are_gated(world):
    _, b, _ = world
    with pytest.raises(PermissionError):
        b.windows("test", 160)
    with pytest.raises(PermissionError):
        b.baseline("test", 160)
    assert b.windows("test", 320, allow_test=True).shape[-1] == 1280


def test_inputs_for_every_variant_have_no_label_or_feature_channels(world):
    cfg, b, _ = world
    sc = T.fit_scaler(b.windows("train", 160))
    for v in ("task", "B1", "B2"):
        i = T.make_inputs(b, "val", 160, v, sc)
        assert i.x.shape == (48, 2, 640)
        assert (i.base is not None) == (v == "B2")
    b1 = T.make_inputs(b, "val", 160, "B1", sc).x
    first = b.meta("val").participant == "S005"
    assert abs(float(b1[torch.as_tensor(first.to_numpy())].mean())) < 0.5   # normalised by the participant's own baseline


def test_b2_pipeline_end_to_end_and_test_set_never_used_for_selection(world, tmp_path):
    from focus_eeg import b2, report_b2
    cfg, b, res = world
    cfg = {**cfg, "b2": {"archs": ["EEGNet", "ShallowFBCSPNet", "LSTM2", "Deep4Net"],
                         "cross_rate_eligible": ["EEGNet", "ShallowFBCSPNet", "LSTM2"], "lr_grid": [0.001, 0.0003]}}
    out = tmp_path / "out"; out.mkdir()
    df = b2.b2_runs(b, cfg, out, "cpu", {}, log=lambda *_: None)
    assert set(df[df.variant == "B2"].arch) == {"EEGNet", "ShallowFBCSPNet", "LSTM2", "Deep4Net"}
    for f in (b.work.glob("S007*"), b.work.glob("S008*")):          # selection must not need the test windows
        for p in f:
            p.rename(p.with_suffix(".hidden"))
    sel = b2.b2_select(df, cfg, out)
    for p in list(b.work.glob("*.hidden")):
        p.rename(p.with_suffix(".npz"))
    assert sel["selected_for_cross_rate"]["arch"] != "Deep4Net" and sel["reference"]["model"] == "B2 LSTM2"
    allm = b2.b2_final(b, cfg, out, sel, "cpu")
    assert set(allm[allm.model == "B2 EEGNet"].rate.astype(str)) == {"160", "100", "80", "320", "median"}
    assert set(allm[allm.model == "B2 Deep4Net"].rate.astype(str)) == {"160"}
    p = pd.read_csv(out / "final_b2" / "EEGNet" / "predictions_test.csv.gz")      # frozen checkpoint reproduces its 160 Hz predictions
    prim = [c for c in sel["candidates"] if c["arch"] == "EEGNet"][0]["primary_id"]
    net, ck = T.load_checkpoint(out / "runs" / prim / "checkpoint.pt", "cpu")
    again = T.predict(net, T.make_inputs(b, "test", 160, "B2", ck["scaler"], allow_test=True))
    assert len(p) == 48 and np.allclose(again, p.pred_160, atol=1e-4)
    (out / "data_checks.json").write_text(json.dumps({"feature_fidelity": {"train": 0, "val": 0, "test": 0}, "baseline_participants": 8}))
    text = report_b2.write(out, cfg, res).read_text()
    assert "Selected for the cross-rate experiment" in text and "Limitations" in text
