import csv
import shutil
import subprocess
import sys
from pathlib import Path

from openpyxl import load_workbook


def run(*command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.strip()


def test_dvc_restores_two_data_versions_and_reproduces_features(tmp_path):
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
    dataset = data / demo.name
    snapshots = []
    for version, price in (("v1", 5_200_000), ("v2", 6_200_000)):
        if version == "v2":
            book = load_workbook(dataset)
            book.active["D2"] = "6 200 000 ₽"
            book.save(dataset)

        run(*dvc, "add", "data", cwd=source)
        run(*dvc, "repro", "prepare", cwd=source)
        run(*dvc, "push", "data.dvc", cwd=source)
        run("git", "add", ".", cwd=source)
        run(
            "git", "-c", "user.name=DVC Test", "-c", "user.email=dvc-test@example.invalid",
            "commit", "-m", f"Track test dataset {version}", cwd=source,
        )
        expected_csvs = {
            name: (source / "features" / name).read_bytes()
            for name in ("raw_features.csv", "train_features.csv")
        }
        commit = run("git", "rev-parse", "HEAD", cwd=source)
        snapshots.append((commit, dataset.read_bytes(), expected_csvs, price))

    assert snapshots[0][1] != snapshots[1][1]
    for index, (commit, expected_xlsx, expected_csvs, price) in enumerate(snapshots):
        restored = tmp_path / f"restored-{index}"
        run("git", "clone", str(source), str(restored), cwd=tmp_path)
        run("git", "switch", "--detach", commit, cwd=restored)
        assert not (restored / "data").exists()
        run(*dvc, "pull", "data.dvc", cwd=restored)
        assert (restored / "data" / demo.name).read_bytes() == expected_xlsx
        run(*dvc, "repro", "prepare", cwd=restored)

        for name, contents in expected_csvs.items():
            assert (restored / "features" / name).read_bytes() == contents
        with (restored / "features/raw_features.csv").open(encoding="utf-8-sig", newline="") as stream:
            assert [row["id"] for row in csv.DictReader(stream)] == ["1001", "1002", "1003", "1004"]
        with (restored / "features/train_features.csv").open(encoding="utf-8-sig", newline="") as stream:
            assert {row["id"]: float(row["price"]) for row in csv.DictReader(stream)} == {
                "1001": price,
                "1002": 11_300_000,
                "1003": 13_900_000,
            }
