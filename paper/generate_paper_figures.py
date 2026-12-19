from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
W, H = 2400, 1400
BG = (252, 252, 250)
INK = (31, 41, 51)
MUTED = (91, 105, 119)
GRID = (218, 224, 228)
COLORS = {
    "Baseline": (105, 114, 124),
    "Per-token": (38, 116, 181),
    "Custom recurrent": (104, 108, 114),
    "RMT-style": (193, 91, 48),
    "KVM-style": (124, 83, 181),
}
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def font(size, bold=False):
    try:
        return ImageFont.truetype(BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def text(draw, xy, value, size=28, fill=INK, bold=False, anchor=None):
    draw.text(xy, value, font=font(size, bold), fill=fill, anchor=anchor)


def vertical_text(img, xy, value, size=27, fill=MUTED, bold=False):
    label_font = font(size, bold)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1), (0, 0, 0, 0)))
    bounds = probe.textbbox((0, 0), value, font=label_font)
    side = max(220, bounds[2] - bounds[0] + 80)
    layer = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    layer_draw = ImageDraw.Draw(layer)
    layer_draw.text((side // 2, side // 2), value, font=label_font, fill=fill,
                    anchor="mm")
    layer = layer.rotate(90, expand=True)
    img.paste(layer, (xy[0] - layer.width // 2, xy[1] - layer.height // 2),
              layer)


def save(img, name):
    img.save(OUT / name, "PDF", resolution=300.0)
    img.save(OUT / name.replace(".pdf", ".png"))


def base(title, subtitle=""):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    text(d, (110, 75), title, 58, bold=True)
    if subtitle:
        text(d, (112, 145), subtitle, 29, MUTED)
    return img, d


def legend(d, items, x=130, y=235, gap=330):
    for i, name in enumerate(items):
        xx = x + i * gap
        d.ellipse((xx, y - 12, xx + 26, y + 14), fill=COLORS[name])
        text(d, (xx + 42, y), name, 27, MUTED, anchor="lm")


def draw_panel(d, box, title, xs, series, xlabel, y_max=1.0):
    left, top, right, bottom = box
    text(d, ((left + right) // 2, top - 70), title, 34, bold=True, anchor="mm")
    for frac in (0, .25, .5, .75, 1):
        y = bottom - int(frac * (bottom - top))
        d.line((left, y, right, y), fill=GRID, width=2)
        text(d, (left - 25, y), f"{frac*y_max:.2f}", 24, MUTED, anchor="rm")
    d.line((left, top, left, bottom), fill=MUTED, width=3)
    d.line((left, bottom, right, bottom), fill=MUTED, width=3)
    x_positions = [
        left + int(i * (right - left) / max(1, len(xs) - 1))
        for i in range(len(xs))
    ]
    for x, label in zip(x_positions, xs):
        d.line((x, bottom, x, bottom + 12), fill=MUTED, width=2)
        text(d, (x, bottom + 35), str(label), 24, MUTED, anchor="ma")
    for name, values in series.items():
        points = []
        for x, value in zip(x_positions, values):
            y = bottom - int((value / y_max) * (bottom - top))
            points.append((x, y))
        d.line(points, fill=COLORS[name], width=7, joint="curve")
        for x, value in points:
            d.ellipse((x - 11, value - 11, x + 11, value + 11),
                      fill=COLORS[name], outline=BG, width=3)
    text(d, ((left + right) // 2, bottom + 100),
         xlabel,
         27, MUTED, anchor="ma")
    vertical_text(d._image, (left - 110, (top + bottom) // 2), "Accuracy")


def architecture():
    img, d = base("Memory Allocation Across Architectures",
                  "Persistent-state organization and retrieval structure")
    labels = ["Full KV", "Per-token", "Custom recurrent", "RMT-style", "KVM-style"]
    widths = [400, 400, 400, 400, 400]
    gap = 20
    x0 = 120
    # The uncompressed reference is intentionally separated from the
    # matched compressed-state mechanisms.
    bx0 = x0 + widths[0] + gap
    bx1 = x0 + sum(widths) + 4 * gap
    d.rounded_rectangle((x0 + 8, 275, x0 + widths[0] - 8, 322),
                        radius=10, fill=(239, 242, 244))
    text(d, (x0 + widths[0] // 2, 299), "UNCOMPRESSED REFERENCE", 22,
         MUTED, bold=True, anchor="mm")
    d.line((bx0, 299, bx1, 299), fill=INK, width=4)
    d.line((bx0, 299, bx0, 326), fill=INK, width=4)
    d.line((bx1, 299, bx1, 326), fill=INK, width=4)
    text(d, ((bx0 + bx1) // 2, 274), "Comparable compressed historical-state budget",
         27, INK, bold=True, anchor="mm")

    y0 = 390
    for i, label in enumerate(labels):
        x = x0 + i * (widths[0] + gap)
        color = COLORS["Baseline"] if label == "Full KV" else COLORS[label]
        if i:
            divider_x = x - gap // 2
            d.line((divider_x, 345, divider_x, 1065), fill=(232, 235, 237), width=2)
        text(d, (x + widths[i] // 2, 370), label, 32, INK, bold=True, anchor="mm")
        if label == "Full KV":
            text(d, (x + widths[i] // 2, 425), "Full-width K/V per token", 23,
                 MUTED, anchor="mm")
            for j in range(7):
                yy = y0 + j * 77
                d.rounded_rectangle((x + 25, yy, x + widths[i] - 25, yy + 48),
                                    radius=8, fill=color)
                text(d, (x + widths[i] // 2, yy + 24), "K/V state", 20,
                     (255, 255, 255), anchor="mm")
            text(d, (x + widths[i] // 2, 1005), "No compression", 24,
                 MUTED, bold=True, anchor="mm")
            text(d, (x + widths[i] // 2, 1050), "state grows with context", 22,
                 MUTED, anchor="mm")
        elif label == "Per-token":
            text(d, (x + widths[i] // 2, 425), "Many small token states", 23,
                 MUTED, anchor="mm")
            for row in range(4):
                for col in range(4):
                    xx = x + 26 + col * 91
                    yy = y0 + 80 + row * 112
                    d.rounded_rectangle((xx, yy, xx + 76, yy + 70),
                                        radius=8, fill=color)
            text(d, (x + widths[i] // 2, 1005), "Direct token lookup", 24,
                 MUTED, bold=True, anchor="mm")
            text(d, (x + widths[i] // 2, 1050), "one compressed state per token", 22,
                 MUTED, anchor="mm")
        elif label == "Custom recurrent":
            text(d, (x + widths[i] // 2, 425), "Few rich recurrent slots", 23,
                 MUTED, anchor="mm")
            for row in range(2):
                yy = y0 + 75 + row * 190
                d.rounded_rectangle((x + 40, yy, x + widths[i] - 40, yy + 120),
                                    radius=12, fill=color)
                text(d, (x + widths[i] // 2, yy + 60), "rich slot", 25,
                     (255, 255, 255), anchor="mm")
            text(d, (x + widths[i] // 2, 1005), "Pool and update", 24,
                 MUTED, bold=True, anchor="mm")
            text(d, (x + widths[i] // 2, 1050), "few slots summarize chunks", 22,
                 MUTED, anchor="mm")
        elif label == "RMT-style":
            text(d, (x + widths[i] // 2, 425), "Memory-token states", 23,
                 MUTED, anchor="mm")
            for row in range(2):
                for col in range(2):
                    xx = x + 42 + col * 205
                    yy = y0 + 75 + row * 190
                    d.rounded_rectangle((xx, yy, xx + 150, yy + 120),
                                        radius=12, fill=color)
                    text(d, (xx + 75, yy + 60), "memory", 21,
                         (255, 255, 255), anchor="mm")
            text(d, (x + widths[i] // 2, 1005), "Self-attention update", 24,
                 MUTED, bold=True, anchor="mm")
            text(d, (x + widths[i] // 2, 1050), "few learned memory tokens", 22,
                 MUTED, anchor="mm")
        else:
            text(d, (x + widths[i] // 2, 412), "Compressed history", 22,
                 MUTED, anchor="mm")
            text(d, (x + widths[i] // 2, 440), "+ exact local window", 22,
                 MUTED, anchor="mm")
            d.rounded_rectangle((x + 35, y0 + 65, x + widths[i] - 35, y0 + 275),
                                radius=12, fill=color)
            text(d, (x + widths[i] // 2, y0 + 135), "compressed", 25,
                 (255, 255, 255), anchor="mm")
            text(d, (x + widths[i] // 2, y0 + 185), "history", 25,
                 (255, 255, 255), anchor="mm")
            d.rounded_rectangle((x + 35, y0 + 325, x + widths[i] - 35, y0 + 495),
                                radius=12, outline=color, width=7)
            text(d, (x + widths[i] // 2, y0 + 380), "exact local", 25,
                 color, anchor="mm")
            text(d, (x + widths[i] // 2, y0 + 435), "window", 25,
                 color, anchor="mm")
            text(d, (x + widths[i] // 2, 1005), "Similarity-based merge", 24,
                 MUTED, bold=True, anchor="mm")
            text(d, (x + widths[i] // 2, 1050), "bounded exact state is separate", 22,
                 MUTED, anchor="mm")
    d.line((120, 1130, W - 120, 1130), fill=GRID, width=2)
    text(d, (W // 2, 1182),
         "Filled blocks: persistent state.  Outline: bounded exact local state.",
         24, MUTED, anchor="mm")
    text(d, (W // 2, 1232),
         "Full KV is uncompressed; the other four vary allocation and update/read mechanism under a comparable compressed historical-state budget.",
         22, MUTED, anchor="mm")
    save(img, "memory_layout.pdf")


def real_lm_loss():
    img, d = base("35M Language Modeling",
                  "Validation loss; lower is better")
    methods = [
        ("Baseline", 1.547),
        ("Per-token", 1.581),
        ("Recurrent 8x32768", 1.709),
        ("Recurrent 128x2048", 1.703),
        ("KVM-style", 1.579),
        ("RMT-style", 1.878),
    ]
    panels = [
        ("TinyStories", 1.45, 1.93,
         [1.547, 1.581, 1.709, 1.703, 1.579, 1.680]),
        ("WikiText-103", 3.55, 3.95,
         [3.621, 3.686, 3.794, 3.750, 3.682, 3.720]),
    ]
    colors = [COLORS["Baseline"], COLORS["Per-token"],
              COLORS["Custom recurrent"], COLORS["Custom recurrent"],
              COLORS["KVM-style"], COLORS["RMT-style"]]
    for p, (dataset, xmin, xmax, values) in enumerate(panels):
        left = 490 + p * 1040
        right = left + 660
        top = 405
        bottom = 1115
        text(d, ((left + right) // 2, 315), dataset, 46, bold=True, anchor="mm")
        for frac in (0, .25, .5, .75, 1):
            x = left + int(frac * (right - left))
            d.line((x, top, x, bottom), fill=GRID, width=3)
            value = xmin + frac * (xmax - xmin)
            text(d, (x, bottom + 38), f"{value:.2f}", 31, MUTED, anchor="ma")
        d.line((left, bottom, right, bottom), fill=MUTED, width=4)
        for i, (name, _,) in enumerate(methods):
            y = top + int((i + 0.5) * (bottom - top) / len(methods))
            value = values[i]
            x = left + int((value - xmin) / (xmax - xmin) * (right - left))
            d.line((left, y, x, y), fill=colors[i], width=20)
            d.ellipse((x - 20, y - 20, x + 20, y + 20),
                      fill=colors[i], outline=BG, width=4)
            text(d, (left - 28, y), name, 32, colors[i], bold=True, anchor="rm")
        text(d, ((left + right) // 2, bottom + 115), "Validation loss",
             35, MUTED, bold=True, anchor="ma")
    save(img, "real_lm_loss.pdf")


def length_curves():
    img, d = base("Synthetic Recall Across Length",
                  "Exact-recall accuracy over increasing sequence length and retrieval gap")
    legend(d, ["Per-token", "Custom recurrent", "RMT-style", "KVM-style"], 170, 240, 500)
    text(d, (180, 355), "(a)", 30, INK, bold=True)
    text(d, (1280, 355), "(b)", 30, INK, bold=True)
    draw_panel(
        d, (180, 410, 1120, 1130), "Copy accuracy vs. length",
        [8, 16, 32, 64, 128, 256, 512],
        {
            "Per-token": [1, 1, 1, 1, 1, .996, 1],
            "Custom recurrent": [1, .942, .045, .030, .023, .019, .016],
            "RMT-style": [1, .922, .680, .031, .023, .018, .018],
            "KVM-style": [1, 1, 1, 1, 1, .959, .713],
        },
        "Copy length",
    )
    draw_panel(
        d, (1280, 410, 2220, 1130), "Needle accuracy vs. gap",
        [8, 16, 32, 64, 128, 256, 512, 1024],
        {
            "Per-token": [1, 1, 1, 1, 1, 1, 1, 1],
            "Custom recurrent": [1, 1, .016, .015, .015, .014, .015, .018],
            "RMT-style": [1, 1, .702, .877, .807, .014, .195, .014],
            "KVM-style": [1, 1, 1, 1, 1, 1, 1, 1],
        },
        "Needle gap",
    )
    save(img, "synthetic_length_curves.pdf")


def budget_curve():
    img, d = base("Copy-64 Accuracy Across Compressed-State Capacity",
                  "Accuracy; KVM retains a fixed bounded exact local window")
    legend(d, ["Per-token", "Custom recurrent", "RMT-style", "KVM-style"], 180, 240, 500)
    draw_panel(
        d, (260, 400, 2160, 1130), "Compressed-state budget",
        ["1/8x", "1/4x", "1/2x", "1x"],
        {
            "Per-token": [.590, .982, 1, 1],
            "Custom recurrent": [.030, .032, .031, .031],
            "RMT-style": [.062, .030, .031, .031],
            "KVM-style": [1, .996, 1, 1],
        },
        "Compressed-state budget",
    )
    save(img, "budget_curve.pdf")


def needle_budget():
    img, d = base("Needle-128 Accuracy Across Compressed-State Capacity",
                  "Teacher-forced answer accuracy; capacity is normalized within each architecture")
    legend(d, ["Per-token", "Custom recurrent", "RMT-style", "KVM-style"], 185, 245, 485)

    left, right = 300, 2180
    top, bottom = 400, 1110
    labels = ["1/8x", "1/4x", "1/2x", "1x"]
    x_positions = [left + int(i * (right - left) / 3) for i in range(4)]

    for frac in (0, .2, .4, .6, .8, 1):
        y = bottom - int(frac * (bottom - top))
        d.line((left, y, right, y), fill=GRID, width=3)
        text(d, (left - 25, y), f"{frac:.1f}", 29, MUTED, anchor="rm")
    d.line((left, top, left, bottom), fill=MUTED, width=4)
    d.line((left, bottom, right, bottom), fill=MUTED, width=4)
    for x, label in zip(x_positions, labels):
        d.line((x, bottom, x, bottom + 13), fill=MUTED, width=3)
        text(d, (x, bottom + 45), label, 31, MUTED, bold=True, anchor="ma")

    def point_y(value):
        return bottom - int(value * (bottom - top))

    # Draw the near-floor custom recurrent series first so it remains visible.
    recurrent = [.015, .015, .015, .015]
    recurrent_points = [(x, point_y(value)) for x, value in zip(x_positions, recurrent)]
    d.line(recurrent_points, fill=COLORS["Custom recurrent"], width=14)
    for x, y in recurrent_points:
        d.ellipse((x - 17, y - 17, x + 17, y + 17),
                  fill=COLORS["Custom recurrent"], outline=BG, width=4)

    rmt = [1, 1, .689, .807]
    rmt_points = [(x, point_y(value)) for x, value in zip(x_positions, rmt)]
    d.line(rmt_points, fill=COLORS["RMT-style"], width=14)
    for x, y in rmt_points:
        d.ellipse((x - 18, y - 18, x + 18, y + 18),
                  fill=COLORS["RMT-style"], outline=BG, width=4)

    # Per-token and KVM share ceiling accuracy. Offset only their markers so
    # both series remain visible without altering the y-value.
    ceiling_y = point_y(1)
    d.line((left, ceiling_y, right, ceiling_y), fill=COLORS["Per-token"], width=10)
    d.line((left, ceiling_y, right, ceiling_y), fill=COLORS["KVM-style"], width=6)
    for x in x_positions:
        blue_x = x - 10
        purple_x = x + 10
        d.ellipse((blue_x - 15, ceiling_y - 15, blue_x + 15, ceiling_y + 15),
                  fill=COLORS["Per-token"], outline=BG, width=3)
        d.polygon([(purple_x, ceiling_y - 17), (purple_x + 17, ceiling_y),
                   (purple_x, ceiling_y + 17), (purple_x - 17, ceiling_y)],
                  fill=COLORS["KVM-style"], outline=BG, width=3)

    text(d, ((left + right) // 2, bottom + 125), "Compressed-state capacity",
         35, MUTED, bold=True, anchor="ma")
    vertical_text(img, (left - 125, (top + bottom) // 2), "Answer accuracy", 33, MUTED, bold=True)
    text(d, (W // 2, 1290),
         "Per-token and KVM-style both remain at ceiling across the tested capacity range.",
         25, MUTED, anchor="mm")
    save(img, "budget_curve_needle.pdf")


def rmt_vs_per_token():
    img, d = base("Representative Synthetic Recall",
                  "Mean accuracy; intervals show reported standard deviations across repeated runs")

    labels = ["Copy-32", "Copy-64", "Needle-32", "Needle-64", "Random KV-16"]
    series = {
        "Baseline": ([1.000, 1.000, 1.000, 1.000, 0.157], [0.000] * 5),
        "Per-token": ([1.000, 1.000, 1.000, 1.000, 0.168], [0.000, 0.000, 0.000, 0.000, 0.005]),
        "Custom recurrent": ([0.045, 0.030, 0.016, 0.015, 0.123], [0.008, 0.004, 0.003, 0.002, 0.000]),
        "RMT-style": ([0.680, 0.031, 0.702, 0.877, 0.098], [0.491, 0.005, 0.225, 0.104, 0.053]),
        "KVM-style": ([1.000, 1.000, 1.000, 1.000, 0.156], [0.000, 0.000, 0.000, 0.000, 0.009]),
    }

    plot_colors = dict(COLORS)
    plot_colors["Baseline"] = (47, 137, 105)
    marker_kinds = {
        "Baseline": "circle",
        "Per-token": "diamond",
        "Custom recurrent": "square",
        "RMT-style": "triangle",
        "KVM-style": "ring",
    }
    names = list(series)

    def marker(x, y, name, size=15):
        color = plot_colors[name]
        kind = marker_kinds[name]
        if kind == "circle":
            d.ellipse((x - size, y - size, x + size, y + size), fill=color,
                      outline=BG, width=3)
        elif kind == "diamond":
            d.polygon([(x, y - size - 2), (x + size + 2, y),
                       (x, y + size + 2), (x - size - 2, y)],
                      fill=color, outline=BG, width=3)
        elif kind == "square":
            d.rounded_rectangle((x - size, y - size, x + size, y + size),
                                radius=3, fill=color, outline=BG, width=3)
        elif kind == "triangle":
            d.polygon([(x, y - size - 3), (x + size + 3, y + size),
                       (x - size - 3, y + size)], fill=color,
                      outline=BG, width=3)
        else:
            d.ellipse((x - size, y - size, x + size, y + size), fill=BG,
                      outline=color, width=7)

    legend_y = 230
    legend_xs = [260, 660, 1060, 1510, 1900]
    for x, name in zip(legend_xs, names):
        marker(x, legend_y, name, 13)
        text(d, (x + 32, legend_y), name, 26, MUTED, anchor="lm")

    left, right = 470, 2180
    top, bottom = 350, 1160
    row_centers = [425, 585, 745, 905, 1065]
    method_offsets = [-44, -22, 0, 22, 44]

    for i, center in enumerate(row_centers):
        if i % 2 == 0:
            d.rounded_rectangle((left - 15, center - 68, right + 15, center + 68),
                                radius=8, fill=(247, 248, 248))
        text(d, (left - 35, center), labels[i], 30, INK, bold=True, anchor="rm")
        if i < len(row_centers) - 1:
            divider = (center + row_centers[i + 1]) // 2
            d.line((left, divider, right, divider), fill=GRID, width=2)

    for tick in (0, .2, .4, .6, .8, 1):
        x = left + int(tick * (right - left))
        d.line((x, top, x, bottom), fill=GRID, width=3)
        text(d, (x, bottom + 38), f"{tick:.1f}", 28, MUTED, anchor="ma")
    d.line((left, top, left, bottom), fill=MUTED, width=4)
    d.line((left, bottom, right, bottom), fill=MUTED, width=4)

    def value_x(value):
        return left + int(value * (right - left))

    for task_index, center in enumerate(row_centers):
        for method_index, name in enumerate(names):
            values, errors = series[name]
            value = values[task_index]
            error = errors[task_index]
            y = center + method_offsets[method_index]
            low = value_x(max(0.0, value - error))
            high = value_x(min(1.0, value + error))
            x = value_x(value)
            color = plot_colors[name]
            d.line((low, y, high, y), fill=color, width=7)
            d.line((low, y - 8, low, y + 8), fill=color, width=4)
            d.line((high, y - 8, high, y + 8), fill=color, width=4)
            marker(x, y, name, 14)

    text(d, ((left + right) // 2, 1260), "Accuracy", 34, MUTED,
         bold=True, anchor="mm")
    save(img, "rmt_vs_per_token.pdf")


if __name__ == "__main__":
    architecture()
    real_lm_loss()
    length_curves()
    budget_curve()
    needle_budget()
    rmt_vs_per_token()
