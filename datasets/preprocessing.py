from collections import Counter
from pathlib import Path

import pandas as pd


def inspect_elpv_labels(labels_file: str | Path) -> dict[str, object]:
    labels_file = Path(labels_file)
    frame = pd.read_csv(
        labels_file,
        sep=r"\s+",
        header=None,
        names=["image_path", "defect_probability", "module_type"],
        dtype={"image_path": str, "module_type": str},
    )

    probabilities = frame["defect_probability"].astype(float)
    binary_labels = (probabilities == 0.0).astype(int)

    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("ELPV defect probabilities must be between 0 and 1")

    return {
        "total_images": len(frame),
        "probability_distribution": Counter(probabilities.tolist()),
        "module_distribution": Counter(frame["module_type"].tolist()),
        "binary_distribution": Counter(binary_labels.tolist()),
        "defective": int((binary_labels == 0).sum()),
        "defect_free": int((binary_labels == 1).sum()),
    }
