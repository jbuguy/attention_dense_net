import csv
import json
from pathlib import Path


class TrainingHistory:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict[str, float | int]] = []

    def log(self, row: dict[str, float | int]) -> None:
        self.rows.append(row)
        csv_file = self.output_dir / "history.csv"
        with csv_file.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)
        (self.output_dir / "history.json").write_text(
            json.dumps(self.rows, indent=2),
            encoding="utf-8",
        )
