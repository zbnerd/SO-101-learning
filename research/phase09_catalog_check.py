"""Before randomization, verify each distinct proxy and both destinations independently."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import phase09_table as scene
from phase09_table import h, cat, ins


def main():
    table = scene.Table()
    rows = []
    names = (*cat.NAMES, *cat.VARIANTS, *cat.UNKNOWN)
    fig, axes = plt.subplots((len(names)+4)//5, 5, figsize=(12, 10), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    with table.mj.Renderer(table.m, height=192, width=256) as renderer:
        for i, name in enumerate(names):
            table.configure(0, False)
            _, base, cam = table.capture(renderer)
            layout = [scene.prop(name, [.18, .19], i%len(scene.PALETTE))]
            table.place(layout)
            rgb, depth, cam, ids = table.capture(renderer, True)
            label, = table.labels(ids, layout)
            x, y, r, b = label["box"]
            signal = int(((base-depth > .002)[y:b, x:r] & label["crop"]).sum())
            rows.append(dict(name=name, cls=label["cls"], visible_pixels=label["pixels"],
                             depth_pixels=signal, valid=signal >= 5 and np.isfinite(depth).all()))
            a = axes.flat[i]
            a.imshow(rgb[max(0,y-5):b+5, max(0,x-5):r+5], interpolation="nearest")
            a.set_title(name, fontsize=10)
    fig.savefig(h.OUT/"catalog.png", dpi=120)
    h.write("catalog.csv", rows)
    record = dict(registry=h.digest(Path(cat.__file__)), table=h.digest(Path(scene.__file__)),
                  classes=cat.NAMES, count=len(names), passed=bool(all(r["valid"] for r in rows)))
    (h.OUT/"catalog.json").write_text(json.dumps(record, indent=2)+"\n")
    print(record)


if __name__ == "__main__":
    main()
