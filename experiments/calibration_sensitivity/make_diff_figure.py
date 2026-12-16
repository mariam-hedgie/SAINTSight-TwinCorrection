#!/usr/bin/env python3
"""Top view of where two runs removed bone: both, only the first, only the second.

usage: make_diff_figure.py <run_a> <run_b> <pre-drill seg.nrrd> <out.png>
"""
import sys

import nrrd
import numpy as np
from PIL import Image, ImageDraw

run_a, run_b, reference, out = sys.argv[1:]
ref = nrrd.read(reference)[0] > 0  # [layer, x, y, z]
removed = [ref.any(axis=0) & ~(nrrd.read(f"{r}/drilled_anatomy.seg.nrrd")[0] > 0).any(axis=0)
           for r in (run_a, run_b)]

# Project along the axis the drill goes in: the one that varies least across the cut.
both_runs = removed[0] | removed[1]
points = np.argwhere(both_runs)
depth_axis = int(np.argmin(np.ptp(points, axis=0)))
a, b = (r.any(axis=depth_axis) for r in removed)
plate = ref.any(axis=0).any(axis=depth_axis)

rgb = np.full(plate.shape + (3,), 255, np.uint8)
rgb[plate] = (225, 220, 205)
rgb[a & b] = (90, 90, 90)
rgb[a & ~b] = (214, 69, 65)
rgb[b & ~a] = (52, 120, 200)

# crop to the cut, with a margin
rows, cols = np.nonzero(a | b)
pad = 8
crop = rgb[max(rows.min() - pad, 0):rows.max() + pad, max(cols.min() - pad, 0):cols.max() + pad]
if crop.shape[1] > crop.shape[0]:
    crop = np.rot90(crop)
scale = 600 // crop.shape[0] + 1
img = Image.fromarray(np.ascontiguousarray(crop))
img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)

canvas = Image.new("RGB", (max(img.width, 200) + 20, img.height + 80), "white")
canvas.paste(img, (10, 70))
draw = ImageDraw.Draw(canvas)
for i, (color, text) in enumerate([((90, 90, 90), "removed in both"),
                                   ((214, 69, 65), "default only"),
                                   ((52, 120, 200), "pivot +1 mm only")]):
    draw.rectangle([10, 8 + 20 * i, 22, 20 + 20 * i], fill=color)
    draw.text((28, 9 + 20 * i), text, fill="black")
canvas.save(out)
print(out, canvas.size)
