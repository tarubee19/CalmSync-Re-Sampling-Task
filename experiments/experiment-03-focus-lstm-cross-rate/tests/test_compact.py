import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from focus_lstm import compact, data, model as M  # noqa: E402

CFG = yaml.safe_load((ROOT / "config/experiment.yaml").read_text())


def test_compact_architecture():
    net = M.FocusLSTM(**compact.COMPACT)
    assert (net.lstm.num_layers, net.lstm.hidden_size) == (1, 32)
    assert sum(p.numel() for p in net.parameters()) == 6721
    assert sum(p.numel() for p in M.FocusLSTM(**CFG["model"]).parameters()) == 54849


def test_rebuilt_windows_equal_the_original_pipeline():
    x = np.random.default_rng(0).normal(0, 20, (2, 30 * 160))
    orig = data.process_signal(x, CFG)
    keep = np.arange(0, len(orig["starts"]), 2)                      # as if some windows had failed QC
    man = pd.DataFrame({"recording": "S001R03", "start_s": orig["starts"][keep], "row": np.arange(len(keep))})
    new = compact.windows_for(man, {"S001R03": x}, CFG["rates"], CFG)
    for fs in CFG["rates"]:
        assert np.array_equal(new[fs], orig["windows"][fs][keep])


def test_reproduction_check_rejects_mismatches():
    a = pd.DataFrame({"window_id": ["a", "b"], "focus": [1.0, 2.0], **{f"pred_{r}": [3.0, 4.0] for r in CFG["rates"]}})
    assert compact.check_reproduces(a, a.copy(), CFG) == 0
    for bad in (a.iloc[::-1], a.assign(focus=[1.0, 3.0]), a.assign(pred_80=[3.0, 5.0])):
        with pytest.raises(AssertionError):
            compact.check_reproduces(a, bad, CFG)
