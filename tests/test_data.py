import numpy as np
import pandas as pd
import pytest

from dhveegnet.config import load_config
from dhveegnet.data import blocks, lemon, tuab
from dhveegnet.data.dataset import Segments
from dhveegnet.data.prepare import prepare
from dhveegnet.data.recording import Recording, read_edf, read_eeglab
from dhveegnet.data.split import split_subjects


def recording(names, samples=2000, sfreq=250.0, **kwargs):
    data = np.random.default_rng(0).normal(0, 5, (len(names), samples)).astype(np.float32)
    return Recording(data, sfreq, list(names), "s1", "s1_r", **kwargs)


def test_missing_channel_policies():
    rec = recording(["Cz", "Fz"])
    assert blocks.select_channels(rec, ["Fz", "Cz", "Pz"], "drop_recording") is None
    out = blocks.select_channels(rec, ["Fz", "Cz", "Pz"], "zero_with_mask")
    assert out.mask.tolist() == [1, 1, 0] and not out.data[2].any()
    np.testing.assert_array_equal(out.data[0], rec.data[1])
    rec = recording(["Fz", "Cz", "C3", "C4", "Oz"])
    out = blocks.select_channels(rec, ["Fz", "Cz", "Pz", "C3", "C4", "Oz"], "interpolate")
    assert np.abs(out.data[2]).max() > 0 and np.isfinite(out.data).all()


def test_segments_never_cross_a_boundary():
    rec = recording(["Cz"], samples=2500, boundaries=[1200])
    starts = [s for s, _ in blocks.segment(rec, 1000)]
    assert starts == [0, 1200]


def test_filter_removes_mains_and_keeps_alpha():
    t = np.arange(5000) / 250
    rec = Recording((np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 10 * t))[None].astype(np.float32),
                    250.0, ["Cz"], "s", "r")
    out = blocks.filter_recording(rec, [0.5, 100.0], 50.0).data[0, 1000:-1000]
    np.testing.assert_allclose(out, np.sin(2 * np.pi * 10 * t)[1000:-1000], atol=0.05)


@pytest.mark.parametrize("kind,expected", [("nan", "nan_or_inf"), ("flat", "flat_channel"),
                                           ("spike", "extreme_amplitude"), ("clip", "saturated"), ("ok", None)])
def test_quality_control(kind, expected):
    seg = np.random.default_rng(1).normal(0, 20, (3, 1000)).astype(np.float32)
    if kind == "nan":
        seg[0, 3] = np.nan
    elif kind == "flat":
        seg[1] = 0
    elif kind == "spike":
        seg[2, 10] = 5000
    elif kind == "clip":
        seg[2] = np.clip(seg[2], -10, 10)
    qc = load_config()["data"]["qc"]
    assert blocks.quality_issue(seg, None, qc) == expected


def test_split_has_no_overlap_and_is_stratified():
    strata = {f"s{i}": ("young" if i < 60 else "old") for i in range(100)}
    out = split_subjects(strata, [0.7, 0.15, 0.15], 0)
    assert set(out) == set(strata)
    counts = pd.Series(out).value_counts()
    assert counts.to_dict() == {"train": 70, "val": 15, "test": 15}
    young_train = sum(out[s] == "train" for s in strata if strata[s] == "young")
    assert abs(young_train - 42) <= 1
    assert out == split_subjects(strata, [0.7, 0.15, 0.15], 0)


def test_prepare_cache_and_train_only_scaling(tmp_path):
    cfg = load_config(overrides={"data.cache": str(tmp_path), "data.scaling": "channel",
                                 "data.synthetic": {"n_subjects": 10, "n_channels": 4, "seconds": 8.0}})
    info = prepare(cfg)
    assert info["n_channels"] == 4 and info["n_samples"] == 1000
    table = pd.read_csv(tmp_path / "segments.csv")
    assert (table.groupby("subject")["split"].nunique() == 1).all()
    assert set(table.condition) == {"EC", "EO"}
    train = Segments(tmp_path, "train")
    x = np.stack([train[i].numpy()[0] for i in range(len(train))])
    np.testing.assert_allclose(x.mean((0, 2)), 0, atol=1e-4)
    np.testing.assert_allclose(x.std((0, 2)), 1, atol=1e-4)
    raw = np.fromfile(tmp_path / "segments.f32", "<f4").reshape(-1, 4, 1000)
    np.testing.assert_allclose(train.to_microvolts(x), raw[train.table.segment], atol=1e-4)


def test_lemon_index_metadata_and_eeglab_reading(tmp_path):
    mne = pytest.importorskip("mne")
    pytest.importorskip("eeglabio")
    info = mne.create_info(["Cz", "Pz"], 250.0, "eeg")
    raw = mne.io.RawArray(np.random.default_rng(0).normal(0, 1e-5, (2, 1500)), info, verbose="error")
    raw.set_annotations(mne.Annotations([2.0], [0.0], ["boundary"]))
    mne.export.export_raw(tmp_path / "sub-010002_EC.set", raw, fmt="eeglab", verbose="error")
    (tmp_path / "meta.csv").write_text("ID,Gender_ 1=female_2=male,Age\nsub-010002,2,65-70\n")
    items = lemon.index(tmp_path, tmp_path / "meta.csv")
    assert items[0]["subject"] == "sub-010002"
    assert items[0]["meta"] == {"condition": "EC", "class": "healthy", "age": 67.5, "age_group": "old",
                                "sex": "M", "age_bin": "65-70"}
    rec = read_eeglab(items[0]["path"], subject="s", recording_id="r")
    assert rec.data.shape == (2, 1500) and rec.boundaries == [500]
    assert 5 < rec.data.std() < 20                                # microvolts
    assert len(lemon.CHANNELS) == 61 == len(set(lemon.CHANNELS))


def test_tuab_names_and_edf(tmp_path):
    mne = pytest.importorskip("mne")
    pytest.importorskip("edfio")
    assert [tuab.clean_name(n) for n in ("EEG FP1-REF", "EEG CZ-LE", "EEG T3-REF", "PHOTIC")] == \
        ["Fp1", "Cz", "T3", "PHOTIC"]
    folder = tmp_path / "train" / "abnormal" / "01_tcp_ar"
    folder.mkdir(parents=True)
    info = mne.create_info(["EEG FP1-REF", "EEG CZ-REF"], 256.0, "eeg")
    raw = mne.io.RawArray(np.random.default_rng(0).normal(0, 1e-5, (2, 2560)), info, verbose="error")
    mne.export.export_raw(folder / "aaaa_s001_t000.edf", raw, fmt="edf", verbose="error")
    item = tuab.index(tmp_path)[0]
    assert item["subject"] == "aaaa" and item["meta"]["class"] == "abnormal"
    rec = tuab.load(item)
    assert rec.ch_names == ["Fp1", "Cz"] and rec.sfreq == 256
    rec = blocks.resample(rec, 250.0)
    assert rec.data.shape == (2, 2500)
    assert read_edf(item["path"], subject="a", recording_id="b").data.shape == (2, 2560)


def test_recording_cap_keeps_classes_balanced():
    from dhveegnet.data.prepare import _filter_items

    items = [{"path": f"{c}/{i:02d}", "meta": {"class": c}} for c in ("abnormal", "normal") for i in range(20)]
    cfg = {"conditions": None, "age_groups": None, "classes": None, "max_recordings": 10, "split_seed": 0}
    picked = [i["meta"]["class"] for i in _filter_items(items, cfg)]
    assert picked.count("abnormal") == picked.count("normal") == 5


def test_one_cache_serves_every_class(tmp_path):
    (tmp_path / "info.json").write_text(
        '{"n_segments": 6, "n_channels": 2, "n_samples": 4, "scaling": {"mode": "none"}}', encoding="utf-8")
    rows = "".join(f"{i},train,{'normal' if i < 4 else 'abnormal'}\n" for i in range(6))
    (tmp_path / "segments.csv").write_text("segment,split,class\n" + rows, encoding="utf-8")
    np.arange(48, dtype="<f4").tofile(tmp_path / "segments.f32")
    assert len(Segments(tmp_path, "train")) == 6
    abnormal = Segments(tmp_path, "train", classes=["abnormal"])
    assert len(abnormal) == 2 and abnormal[0][0, 0, 0].item() == 32.0
    assert len(Segments(tmp_path, "train", 2, ["normal"])) == 2
