"""Check the downloaded BCI IV files against the original experiment manifest."""

from pathlib import Path
import hashlib
import json


def main():
    root = Path(__file__).resolve().parents[1] / "data"
    manifest = json.loads((root / "reference_manifest.json").read_text(encoding="utf-8"))
    if len({(row["dataset"], row["file"]) for row in manifest}) != 36:
        raise SystemExit("Expected a manifest of 36 distinct recordings.")
    failed = []
    for row in manifest:
        path = root / row["dataset"] / row["file"]
        if not path.is_file() or path.stat().st_size != row["bytes"]:
            failed.append(path.name)
            continue
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != row["sha256"]:
                failed.append(path.name)
    if failed:
        raise SystemExit("Missing or mismatched recordings: " + ", ".join(failed))
    print("Verified all 36 original recordings.")


if __name__ == "__main__":
    main()
