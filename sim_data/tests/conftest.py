import os
import sys
from pathlib import Path

import pytest

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))


@pytest.fixture
def saint():
    return Path(
        os.environ.get("SAINT_DIR", SIM.parents[1] / "ros_ws/src/saint/volumetric_drilling_saint")
    )


@pytest.fixture
def phantom(saint):
    return saint / "resources/ros2_test_assets/phantom01"
