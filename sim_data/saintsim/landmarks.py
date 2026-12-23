"""Input transforms and paired landmarks. No registration fitting here."""

import re
from pathlib import Path

import numpy as np
import yaml

from .motion import transform_from_tf_entry


def transform(location):
    """ADF pose in parent frame, translation m and RPY rad."""
    return transform_from_tf_entry(location["position"], location["orientation"])


def body_pose(adf):
    """W_T_body of the volume parent, translation in m."""
    data = yaml.safe_load(Path(adf).read_text())
    volume = data["VOLUME mastoidectomy_volume"]
    return transform(data[volume["parent"]]["location"])


def volume_pose(adf):
    """W_T_volume, translation in m."""
    location = yaml.safe_load(Path(adf).read_text())["VOLUME mastoidectomy_volume"]["location"]
    return body_pose(adf) @ transform(location)


def xyz(point):
    return [float(point[k]) for k in "xyz"]


def load_landmarks(folder, ids=("F_01", "F_03", "F_05", "F_07", "F_08", "F_14"), attempt=3):
    """Matched body CT and W pointer rows, m. P1 accepts registration_output.json."""
    folder = Path(folder)
    if folder.is_file():
        # P1 export contains trailing commas, accepted by the YAML flow parser.
        data = yaml.safe_load(folder.read_text())
        x, y = ([xyz(row) for row in data[key]] for key in ("source_points", "target_points"))
    else:
        data = yaml.safe_load((folder / "phantom01.yaml").read_text())
        x = [xyz(data["fiducial_locations"][name + "_LOC"]) for name in ids]
        sections = re.split(
            r"(?m)^## Attempt (\d+)\s*$", (folder / "registration_data.txt").read_text()
        )
        section = dict(zip(sections[1::2], sections[2::2]))[str(attempt)]
        y = [
            list(map(float, row.split()[2::2]))
            for row in section.splitlines()
            if row.startswith("Saved.")
        ]
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or x.shape != (len(x), 3) or len(x) < 3 or not np.isfinite([x, y]).all():
        raise ValueError("Expected matching finite CT and W landmark rows")
    return x, y
