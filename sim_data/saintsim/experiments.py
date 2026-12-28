"""Expand the phantom01 synthetic design without reading or writing any run outputs."""

from copy import deepcopy
from itertools import product

import yaml

from .landmarks import xyz
from .paths import PHANTOM, SIM

PROVISIONAL = "provisional, not measured"


def plans(path=SIM / "config/experiments.yaml"):
    spec = yaml.safe_load(path.read_text())
    base = yaml.safe_load((SIM / "config/tracker_error.yaml").read_text())
    first = spec["experiment1"]
    tf = yaml.safe_load((PHANTOM / "motions/tf_config.yaml").read_text())
    pivot = xyz(tf["TF marker_body-drill_tip"]["transformation"]["position"])
    base["pivot"]["offset_mm"] = first["pivot_mm"]
    base["registration"].update(first["registration"])
    base["freeplay"].update(
        first["freeplay"], axis_marker=spec["axis_marker"], pivot_marker_m=pivot
    )
    seeds = spec["registration_seeds"]
    if len(set(seeds)) != len(seeds) or len(seeds) < 3:
        raise ValueError("Provide at least three distinct registration seeds")

    def variants(number, condition, sources, **overrides):
        for seed in seeds if "registration" in sources else [None]:
            cfg = deepcopy(base)
            for key, source in cfg.items():
                source["enabled"] = key in sources
                source.update(overrides.get(key, {}))
            name = "synthetic_" + condition
            if seed is not None:
                cfg["registration"]["seed"] = seed
                name += f"_r{seed}"
            cfg["experiment"] = {
                "number": number,
                "id": condition,
                "kind": "synthetic",
                "root_seed": spec["root_seed"],
                "clip": spec["clip"],
                "motion": "phantom01",
                "variant": name,
                "freeplay_status": PROVISIONAL if "freeplay" in sources else "",
            }
            yield name, cfg

    for condition, sources in first["conditions"].items():
        yield from variants(1, condition, sources)
    sweep = spec["experiment2"]
    for axis, size, sign in product(sweep["axes"], sweep["sizes_mm"], [1, -1]):
        offset = [0.0] * 3
        offset["xyz".index(axis)] = size * sign
        name = f"P_{axis}_{'plus' if sign == 1 else 'minus'}_{size:g}mm"
        yield from variants(2, name, ["pivot"], pivot={"offset_mm": offset})
    sweep = spec["experiment3"]
    for count, sigma in product(sweep["counts"], sweep["sigma_mm"]):
        yield from variants(
            3,
            f"R_{count}_{sigma:g}mm",
            ["registration"],
            registration={"count": count, "sigma_mm": sigma},
        )
    sweep = spec["experiment4"]
    for model, size in product(sweep["models"], sweep["sizes_mm"]):
        yield from variants(
            4, f"F_{model}_{size:g}mm", ["freeplay"], freeplay={"model": model, "size_mm": size}
        )
