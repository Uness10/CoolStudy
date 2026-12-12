from pathlib import Path

import pytest
import torch

from coenergy.data import ThermalDataset, list_batch_files, list_batches, load_dataset


def test_list_batch_files(batch_folder: Path) -> None:
    assert [f.name for f in list_batch_files(batch_folder)] == [
        "batch_0.pt",
        "batch_1.pt",
        "batch_2.pt",
    ]


def test_list_batch_files_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list_batch_files(tmp_path)


def test_load_dataset_shapes_and_labels(batch_folder: Path) -> None:
    ds = load_dataset(batch_folder)
    assert len(ds) == 60
    assert ds.n_timesteps == 240
    assert ds.indicator_labels == ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf")
    assert ds.hb.shape == (60, 2)
    assert ds.cdt.shape == (60, 3)
    torch.testing.assert_close(ds.hlc, ds.hb.sum(dim=1))


def test_max_batches_and_rounding(batch_folder: Path) -> None:
    ds = load_dataset(batch_folder, max_batches=1, round_decimals=1)
    assert len(ds) == 20
    torch.testing.assert_close(ds.temperature, ds.temperature.round(decimals=1))


def test_subset_sample_and_frame(batch_folder: Path) -> None:
    ds = load_dataset(batch_folder)
    sub = ds.subset([0, 5, 7])
    assert isinstance(sub, ThermalDataset) and len(sub) == 3
    assert len(ds.sample(10, seed=1)) == 10
    frame = ds.to_frame()
    assert list(frame.columns[:6]) == list(ds.indicator_labels)
    assert frame.shape == (60, 6 + len(ds.solicitation_names))


def _zip(folder: Path, target: Path, names: list[str]) -> Path:
    import zipfile

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(folder / name, f"RT2012ITElourd_2Z_m03d02_h08_dur8h_dt2min/{name}")
    return target


def test_load_from_overlapping_zips(batch_folder: Path, tmp_path_factory) -> None:
    out = tmp_path_factory.mktemp("zips")
    part1 = _zip(batch_folder, out / "part-001.zip", ["batch_0.pt", "batch_1.pt"])
    part2 = _zip(batch_folder, out / "part-002.zip", ["batch_1.pt", "batch_2.pt"])
    refs = list_batches([part1, part2])
    assert [r.name for r in refs] == ["batch_0.pt", "batch_1.pt", "batch_2.pt"]
    from_zip = load_dataset([part1, part2])
    from_folder = load_dataset(batch_folder)
    torch.testing.assert_close(from_zip.indicators, from_folder.indicators)
    torch.testing.assert_close(from_zip.temperature, from_folder.temperature)


def test_numeric_batch_order(tmp_path: Path) -> None:
    from tests.conftest import make_batch

    for i in (10, 2, 1):
        torch.save(make_batch(2, seed=i), tmp_path / f"batch_{i}.pt")
    assert [f.name for f in list_batch_files(tmp_path)] == [
        "batch_1.pt",
        "batch_2.pt",
        "batch_10.pt",
    ]
