import csv
import shutil
import subprocess
import sys
from pathlib import Path


def run(*command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_dvc_restores_data_and_reproduces_features(tmp_path):
    project = Path(__file__).resolve().parents[1]
    source = tmp_path / "source"
    source.mkdir()
    shutil.copytree(project / ".dvc", source / ".dvc", ignore=shutil.ignore_patterns(
        "cache", "tmp", "config.local",
    ))
    for name in (".gitignore", ".dvcignore", "data.dvc", "dvc.yaml", "preprocess.py"):
        shutil.copy2(project / name, source / name)

    data = source / "data"
    data.mkdir()
    demo = project / "tests" / "fixtures" / "listings_demo.xlsx"
    shutil.copy2(demo, data / demo.name)

    dvc = (sys.executable, "-m", "dvc")
    run("git", "init", cwd=source)
    run(*dvc, "add", "data", cwd=source)
    run(*dvc, "repro", "prepare", cwd=source)
    run(*dvc, "push", "data.dvc", cwd=source)
    run("git", "add", ".", cwd=source)
    run("git", "-c", "user.name=DVC Test", "-c", "user.email=dvc-test@example.invalid",
        "commit", "-m", "Track test dataset", cwd=source)

    restored = tmp_path / "restored"
    run("git", "clone", str(source), str(restored), cwd=tmp_path)
    assert not (restored / "data").exists()
    run(*dvc, "pull", "data.dvc", cwd=restored)
    assert (restored / "data" / demo.name).read_bytes() == demo.read_bytes()
    run(*dvc, "repro", "prepare", cwd=restored)

    raw = restored / "features" / "raw_features.csv"
    train = restored / "features" / "train_features.csv"
    for artifact in (raw, train):
        assert artifact.read_bytes() == (source / "features" / artifact.name).read_bytes()
    with raw.open(encoding="utf-8-sig", newline="") as stream:
        assert [row["id"] for row in csv.DictReader(stream)] == ["1001", "1002", "1003", "1004"]
    with train.open(encoding="utf-8-sig", newline="") as stream:
        assert {row["id"]: float(row["price"]) for row in csv.DictReader(stream)} == {
            "1001": 5_200_000,
            "1002": 11_300_000,
            "1003": 13_900_000,
        }
