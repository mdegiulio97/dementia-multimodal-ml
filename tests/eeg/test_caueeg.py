from dementia_ml.eeg import caueeg


def test_split_counts_and_overlap(tmp_path, make_caueeg):
    root = make_caueeg(tmp_path)
    std, no = caueeg.split(root, "dementia", False), caueeg.split(root, "dementia", True)
    assert len(std["train"]) == len(no["train"])
    assert len(caueeg.overlap_serials(root, "test")) == 2
    assert set(no["test"].serial) < set(std["test"].serial)
    assert {"serial", "age", "class_name", "class_label"} <= set(std["train"].columns)


def test_annotations_symptoms_are_lists(tmp_path, make_caueeg):
    a = caueeg.annotations(make_caueeg(tmp_path))
    assert a.serial.str.len().eq(5).all() and a.symptoms.map(type).eq(list).all()


def test_events_have_onsets_in_seconds(tmp_path, make_caueeg):
    root = make_caueeg(tmp_path)
    ev = caueeg.events(root, caueeg.annotations(root).serial[0])
    assert {"onset_s", "description"} <= set(ev.columns) and ev.onset_s.is_monotonic_increasing
    assert ev.loc[ev.description.str.startswith("Photic On"), "onset_s"].iloc[0] == 20.0


def test_root_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("CAUEEG_ROOT", str(tmp_path))
    assert caueeg.root() == tmp_path


def test_events_on_edf_clock_after_pause(tmp_path, make_caueeg):
    root = make_caueeg(tmp_path, pause_s=30.0)
    ev = caueeg.events(root, caueeg.annotations(root).serial[0])
    assert ev.loc[ev.description.str.startswith("Photic On"), "onset_s"].iloc[0] == 20.0
    assert ev.onset_s.max() <= 60.0


def test_data_version_is_annotation_hash(tmp_path, make_caueeg):
    v = caueeg.data_version(make_caueeg(tmp_path))
    assert v.startswith("annotation.json sha256:") and len(v.split(":")[1]) == 12
