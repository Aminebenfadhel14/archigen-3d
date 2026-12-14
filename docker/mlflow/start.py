"""Start the tracking server and optionally seed it from the local MLflow DB."""
import os
from pathlib import Path
import sqlite3
import tempfile
from contextlib import closing


def seed_database(source: Path, destination: Path) -> None:
    if destination.exists() or not source.is_file():
        return

    # SQLite backup includes committed WAL data. Publish a complete copy only.
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        snapshot = Path(directory) / destination.name
        with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)) as original:
            with closing(sqlite3.connect(snapshot)) as copy, copy:
                original.backup(copy)
                relocate_artifacts(copy)
        snapshot.replace(destination)
    print("Seeded MLflow from the local tracking database.", flush=True)


def relocate_artifacts(db: sqlite3.Connection) -> None:
    default = db.execute("SELECT artifact_location FROM experiments WHERE experiment_id = 0").fetchone()
    if not default or not default[0] or not default[0].startswith("file:") or not default[0].endswith("/mlruns/0"):
        return
    local_root = default[0].removesuffix("0")
    legacy_root = "mlflow-artifacts:/legacy/"

    for table, column in (
        ("runs", "artifact_uri"),
        ("logged_models", "artifact_location"),
        ("model_versions", "source"),
        ("model_versions", "storage_location"),
    ):
        # The mounted legacy directory is served through MLflow's artifact proxy.
        if column in {row[1] for row in db.execute(f"PRAGMA table_info({table})")}:
            db.execute(
                f"UPDATE {table} SET {column} = ? || substr({column}, ?) "
                f"WHERE substr({column}, 1, ?) = ?",
                (legacy_root, len(local_root) + 1, len(local_root), local_root),
            )

    # Future runs in the same experiments write into the persistent Docker volume.
    db.execute(
        "UPDATE experiments SET artifact_location = 'mlflow-artifacts:/' || experiment_id "
        "WHERE artifact_location = ? || experiment_id",
        (local_root,),
    )


if __name__ == "__main__":
    root = Path("/tracking")
    database = root / "mlflow.db"
    seed_database(Path("/mlflow-source/mlflow.db"), database)
    os.execvp("mlflow", [
        "mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--workers", "1",
        "--allowed-hosts", "localhost:*,127.0.0.1:*,mlflow:5000",
        "--backend-store-uri", f"sqlite:///{database}",
        "--serve-artifacts", "--artifacts-destination", str(root / "artifacts"),
    ])
