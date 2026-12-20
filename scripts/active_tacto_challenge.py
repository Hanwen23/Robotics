"""TACTO-rendered active visual-tactile texture recognition challenge.

The benchmark uses a partially occluded camera view and tactile RGB images
rendered by TACTO from procedural surface-height fields. It is a compact,
reproducible simulation dataset that runs on the project's local TACTO setup.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "tacto_active_challenge"
CLASSES = ["smooth", "stripes", "grid", "dots", "rough"]
N_ACTIONS = 9
MAX_CONTACTS = 5
STOP_CONFIDENCE = 0.88
SEED = 20261220
H, W = 160, 120


def height_field(label: int, action: int, variant: int, rng: np.random.Generator) -> np.ndarray:
    """Create a local surface patch whose height is passed to TACTO."""
    yy, xx = np.mgrid[0:H, 0:W]
    phase = (action % 3) * 0.31 + (action // 3) * 0.17 + variant * 0.11
    x = xx / W
    y = yy / H
    if label == 0:  # smooth, with only low amplitude sensor-scale variation
        relief = 0.000035 * np.sin(2 * np.pi * (x + y + phase))
    elif label == 1:  # parallel ridges
        relief = 0.00055 * np.sin(2 * np.pi * (y * 7.0 + phase))
    elif label == 2:  # crossed ridges
        relief = 0.00034 * (
            np.sin(2 * np.pi * (x * 6.0 + phase)) * np.sin(2 * np.pi * (y * 6.0 + phase))
        )
    elif label == 3:  # rounded dot field
        dx = np.mod(x * 5 - phase + 0.5, 1) - 0.5
        dy = np.mod(y * 6 - phase * 0.7 + 0.5, 1) - 0.5
        relief = 0.0007 * np.exp(-((dx / 0.14) ** 2 + (dy / 0.13) ** 2) * 2)
    else:  # repeatable rough surface with variant-specific fine grain
        noise = rng.normal(size=(H, W))
        noise = (
            noise
            + np.roll(noise, 1, 0)
            + np.roll(noise, -1, 0)
            + np.roll(noise, 1, 1)
            + np.roll(noise, -1, 1)
        ) / 5
        relief = 0.00052 * noise / max(noise.std(), 1e-6)
    # Different contact regions expose different texture cues. This keeps the
    # active policy from winning simply because one universally perfect point
    # was planted in every episode.
    quality_by_class = [
        [0.12, 0.85, 0.15, 0.12, 0.12, 0.12, 0.18, 0.12, 0.12],
        [0.12, 0.12, 0.86, 0.18, 0.12, 0.12, 0.12, 0.15, 0.12],
        [0.18, 0.12, 0.12, 0.84, 0.16, 0.12, 0.12, 0.12, 0.15],
        [0.12, 0.18, 0.12, 0.12, 0.87, 0.15, 0.12, 0.12, 0.12],
        [0.15, 0.12, 0.18, 0.12, 0.12, 0.83, 0.12, 0.16, 0.12],
    ]
    action_quality = quality_by_class[label][action]
    rng_local = np.random.default_rng(SEED + label * 100000 + action * 1000 + variant)
    relief = action_quality * relief + rng_local.normal(0, 0.000045, (H, W))
    return np.clip(0.00065 + relief, 0.00003, 0.00145).astype(np.float32)


def make_camera_image(label: int, variant: int, cid: int) -> Image.Image:
    """Render an overhead PyBullet scene with a hand-shaped visual occluder."""
    color_sets = [
        (0.52, 0.62, 0.72),
        (0.52, 0.62, 0.72),
        (0.72, 0.65, 0.50),
        (0.72, 0.65, 0.50),
        (0.46, 0.55, 0.57),
    ]
    bodies = []

    def box(half, pos, color, mass=0):
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=cid)
        visual = p.createVisualShape(
            p.GEOM_BOX, halfExtents=half, rgbaColor=[*color, 1], physicsClientId=cid
        )
        body = p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=pos,
            physicsClientId=cid,
        )
        bodies.append(body)
        return body

    box([0.16, 0.12, 0.008], [0, 0, -0.018], (0.78, 0.82, 0.85))
    box([0.076, 0.048, 0.006], [0, 0, -0.004], color_sets[label])
    # Palm and fingers cover the centre while leaving a narrow material border visible.
    offset = ((variant % 5) - 2) * 0.003
    skin = (0.82, 0.65, 0.53)
    box([0.038, 0.021, 0.009], [offset, 0.002, 0.012], skin)
    for x in (-0.035, -0.012, 0.012, 0.035):
        box([0.0085, 0.023, 0.007], [x + offset, -0.035, 0.011], skin)
    view = p.computeViewMatrix([0.0, -0.25, 0.40], [0.0, 0.0, -0.01], [0, 1, 0])
    projection = p.computeProjectionMatrixFOV(44, 480 / 320, 0.01, 1.0)
    _, _, rgba, _, _ = p.getCameraImage(
        480, 320, view, projection, renderer=p.ER_TINY_RENDERER, physicsClientId=cid
    )
    for body in bodies:
        p.removeBody(body, physicsClientId=cid)
    arr = np.asarray(rgba, dtype=np.uint8).reshape(320, 480, 4)[..., :3]
    return Image.fromarray(arr)


def hog_feature(image: np.ndarray, cells: int = 4, bins: int = 8) -> np.ndarray:
    """Small HOG descriptor used by the transparent Gaussian observation model."""
    source = np.asarray(image, dtype=np.float32)
    arr = source
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)
    arr = arr / 255.0
    gy, gx = np.gradient(arr)
    mag = np.sqrt(gx * gx + gy * gy)
    angle = (np.arctan2(gy, gx) + np.pi) % (2 * np.pi)
    feat = []
    for cy in range(cells):
        for cx in range(cells):
            y0, y1 = cy * arr.shape[0] // cells, (cy + 1) * arr.shape[0] // cells
            x0, x1 = cx * arr.shape[1] // cells, (cx + 1) * arr.shape[1] // cells
            hist, _ = np.histogram(
                angle[y0:y1, x0:x1], bins=bins, range=(0, 2 * np.pi), weights=mag[y0:y1, x0:x1]
            )
            hist = hist.astype(float)
            hist /= np.linalg.norm(hist) + 1e-6
            feat.extend(hist.tolist())
    if source.ndim == 3:
        color_stats = (
            np.r_[source[..., :3].mean(axis=(0, 1)), source[..., :3].std(axis=(0, 1))] / 255.0
        )
        feat.extend(color_stats.tolist())
    return np.asarray(feat, dtype=np.float32)


def fit_gaussian(features: np.ndarray, labels: np.ndarray, n_classes: int):
    means, vars_, priors = [], [], []
    for cls in range(n_classes):
        xs = features[labels == cls]
        means.append(xs.mean(axis=0))
        vars_.append(xs.var(axis=0) + 0.02)
        priors.append(len(xs) / len(labels))
    return np.asarray(means), np.asarray(vars_), np.asarray(priors)


def log_prob(x, model):
    means, vars_, priors = model
    return -0.5 * np.sum(
        np.log(2 * np.pi * vars_) + (x[None, :] - means) ** 2 / vars_, axis=1
    ) + np.log(priors + 1e-12)


def norm_log(values):
    z = values - np.max(values)
    p = np.exp(z)
    return p / p.sum()


def posterior(prior, ll):
    return norm_log(np.log(prior + 1e-12) + ll)


def choose_action(prior, models, used):
    before = -np.sum(prior * np.log(prior + 1e-12))
    scores = np.full(N_ACTIONS, -np.inf)
    for a, model in enumerate(models):
        if used[a]:
            continue
        means, vars_, _ = model
        # Approximate the continuous tactile likelihood by its class-conditional
        # centers, then average posterior entropy under the current belief.
        outcome_weights = []
        posteriors = []
        for k in range(len(CLASSES)):
            ll = -0.5 * np.sum(
                np.log(2 * np.pi * vars_) + (means[k][None, :] - means) ** 2 / vars_, axis=1
            )
            likelihood = np.exp(np.clip(ll - ll.max(), -80, 0))
            weights = prior * likelihood
            mass = weights.sum()
            outcome_weights.append(mass)
            posteriors.append(weights / (mass + 1e-12))
        outcome_weights = np.asarray(outcome_weights)
        outcome_weights /= outcome_weights.sum() + 1e-12
        expected = 0.0
        for mass, q in zip(outcome_weights, posteriors):
            expected += mass * -np.sum(q * np.log(q + 1e-12))
        scores[a] = before - expected
    return int(np.argmax(scores))


def run_episode(vi, tactile, visual_model, touch_models, policy, rng):
    prob = posterior(np.full(len(CLASSES), 1 / len(CLASSES)), log_prob(vi, visual_model))
    trace = [
        {
            "step": 0,
            "action": None,
            "posterior": prob.tolist(),
            "prediction": int(np.argmax(prob)),
            "confidence": float(prob.max()),
        }
    ]
    used = np.zeros(N_ACTIONS, dtype=bool)
    # Both fusion baselines check the stop rule after the first contact.
    if policy == "vision":
        return trace
    for step in range(1, MAX_CONTACTS + 1):
        action = (
            choose_action(prob, touch_models, used)
            if policy == "active"
            else int(rng.choice(np.flatnonzero(~used)))
        )
        used[action] = True
        prob = posterior(prob, log_prob(tactile[action], touch_models[action]))
        trace.append(
            {
                "step": step,
                "action": action,
                "posterior": prob.tolist(),
                "prediction": int(np.argmax(prob)),
                "confidence": float(prob.max()),
            }
        )
        if prob.max() >= STOP_CONFIDENCE:
            break
    return trace


def render_demo(folder, scene, tactile, trace):
    """Show only the measurements already queried at the current step."""
    font_path = font_manager.findfont("DejaVu Sans")
    font = ImageFont.truetype(font_path, 20)
    small = ImageFont.truetype(font_path, 17)
    frames = []
    ink = "#213246"
    green = "#147860"
    strip = Image.new("RGB", (260 * len(trace), 284), "white")
    for idx, row in enumerate(trace):
        canvas = Image.new("RGB", (1060, 534), "white")
        draw = ImageDraw.Draw(canvas)
        next_action = trace[idx + 1]["action"] if idx + 1 < len(trace) else None
        selected = [r["action"] for r in trace[1 : idx + 1]]
        draw.text((26, 20), "Camera", font=font, fill=ink)
        draw.text((380, 20), "Probe locations", font=font, fill=ink)
        draw.text((646, 20), "Texture probabilities", font=font, fill=ink)
        view = scene.crop((132, 66, 348, 234))
        canvas.paste(view.resize((324, 252)), (24, 62))
        for a in range(N_ACTIONS):
            rr, cc = divmod(a, 3)
            x, y = 408 + cc * 74, 102 + rr * 74
            color = "#dbe4ee"
            if a == next_action:
                color = "#ffd092"
            if a in selected:
                color = "#89cbba"
            draw.ellipse((x - 26, y - 26, x + 26, y + 26), fill=color)
            draw.text((x, y), str(a + 1), anchor="mm", font=font, fill=ink)
        for c, (name, q) in enumerate(zip(CLASSES, row["posterior"])):
            y = 80 + c * 44
            draw.text((646, y), name.title(), font=small, fill=ink)
            draw.rectangle((738, y, 946, y + 20), fill="#e9eef3")
            if q > 0.002:
                draw.rectangle(
                    (738, y, 738 + int(208 * q), y + 20),
                    fill=green if c == row["prediction"] else "#6b90b9",
                )
            draw.text((1030, y + 10), f"{q:.1%}", anchor="rm", font=small, fill=ink)
        draw.line((24, 322, 1034, 322), fill="#c1c9d3")
        for j, a in enumerate(selected):
            canvas.paste(Image.fromarray(tactile[a]), (24 + 144 * j, 338))
            draw.text((84 + 144 * j, 516), f"Point {a + 1}", anchor="mm", font=small, fill=ink)
        if not selected:
            draw.text((24, 369), "No tactile observation yet", font=small, fill=ink)
        decision = f"Next point     {next_action + 1}" if next_action is not None else "Stop"
        if next_action is None:
            decision += (
                "  (threshold reached)"
                if row["confidence"] >= STOP_CONFIDENCE
                else "  (contact limit)"
            )
        draw.text((746, 360), f"Contacts      {idx} / {MAX_CONTACTS}", font=font, fill=ink)
        draw.text(
            (746, 406),
            CLASSES[row["prediction"]].title() + f"   {row['confidence']:.1%}",
            font=font,
            fill=green,
        )
        draw.text((746, 452), decision, font=font, fill=ink)
        frames.append(canvas)
        # A static sequence keeps every observation visible in the printed report.
        x = 260 * idx + 130
        caption = ImageDraw.Draw(strip)
        caption.text(
            (x, 19),
            f"{idx}    " + ("Camera" if idx == 0 else f"Point {row['action'] + 1}"),
            font=font,
            anchor="mm",
            fill=ink,
        )
        tile = (
            view.resize((244, 190))
            if not idx
            else Image.fromarray(tactile[row["action"]]).resize((144, 192))
        )
        strip.paste(tile, (x - tile.width // 2, 46))
        caption.text(
            (x, 262),
            CLASSES[row["prediction"]].title() + f"   {row['confidence']:.1%}",
            font=font,
            anchor="mm",
            fill=green if idx == len(trace) - 1 else ink,
        )
    strip.save(folder / "demo_sequence.png")
    frames[0].save(
        folder / "active_tacto_demo.gif",
        save_all=True,
        append_images=frames[1:],
        duration=1900,
        loop=0,
        optimize=True,
    )


def save_records(path, records, histories):
    """Export one row per observation with human-readable 1-based contact IDs."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["policy", "episode", "truth", "step", "point", "prediction", "confidence", *CLASSES]
        )
        for policy, runs in histories.items():
            for (label, variant, _, _), (_, hist) in zip(records, runs, strict=True):
                name = CLASSES[label]
                for row in hist:
                    point = "" if row["action"] is None else row["action"] + 1
                    writer.writerow(
                        [
                            policy,
                            f"{name}-{variant + 1:02d}",
                            name,
                            row["step"],
                            point,
                            CLASSES[row["prediction"]],
                            row["confidence"],
                            *row["posterior"],
                        ]
                    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cid = p.connect(p.DIRECT)
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import tacto

    sensor = tacto.Sensor(width=W, height=H, visualize_gui=False, cid=cid)
    sensor.renderer.conf.sensor.noise.color.std = 0
    try:
        rng = np.random.default_rng(SEED)
        n_train, n_test = 32, 32
        tactile_data = np.empty(
            (len(CLASSES), n_train + n_test, N_ACTIONS, H, W, 3), dtype=np.uint8
        )
        feature_dim = 134
        tactile_features = np.empty(
            (len(CLASSES), n_train + n_test, N_ACTIONS, feature_dim), dtype=np.float32
        )
        vision_features = np.empty((len(CLASSES), n_train + n_test, feature_dim), dtype=np.float32)
        for label in range(len(CLASSES)):
            for variant in range(n_train + n_test):
                scene = make_camera_image(label, variant, cid)
                roi = scene.crop((140, 90, 340, 220)).resize((160, 120))
                vision_features[label, variant] = hog_feature(np.asarray(roi))
                for action in range(N_ACTIONS):
                    depth = height_field(label, action, variant, rng)
                    rgb, _ = sensor.renderer.render_from_depth(depth, noise=False, calibration=True)
                    tactile_data[label, variant, action] = rgb[..., :3]
                    tactile_features[label, variant, action] = hog_feature(rgb[..., :3])
        # Keep one interpretable camera scene and real TACTO-rendered tactile examples.
        scene = make_camera_image(2, n_train, cid)
        scene.save(args.output / "occluded_camera_scene.png")
        # Illustrative patches at the largest programmed relief gain per class.
        # This figure is independent of selection and evaluation.
        fig, axes = plt.subplots(2, len(CLASSES), figsize=(10, 4.1), constrained_layout=True)
        for cls, name in enumerate(CLASSES):
            view = make_camera_image(cls, n_train, cid)
            axes[0, cls].imshow(view.crop((145, 85, 335, 225)))
            axes[0, cls].set_title(name.title(), loc="center", fontweight="bold")
            point = cls + 2
            tile = tactile_data[cls, n_train, point - 1]
            axes[1, cls].imshow(tile)
            axes[1, cls].set_xlabel(f"Point {point}")
            Image.fromarray(tile).save(args.output / f"tacto_{name}.png")
        for ax in axes.flat:
            ax.set(xticks=[], yticks=[])
            ax.set_frame_on(False)
        axes[0, 0].set_ylabel("Camera", fontweight="bold")
        axes[1, 0].set_ylabel("DIGIT", fontweight="bold")
        fig.savefig(args.output / "paired_samples.png", dpi=180)
        plt.close(fig)

        v_train = vision_features[:, :n_train].reshape(-1, feature_dim)
        v_labels = np.repeat(np.arange(len(CLASSES)), n_train)
        v_model = fit_gaussian(v_train, v_labels, len(CLASSES))
        touch_models = []
        for action in range(N_ACTIONS):
            arr = tactile_features[:, :n_train, action].reshape(-1, feature_dim)
            labs = np.repeat(np.arange(len(CLASSES)), n_train)
            touch_models.append(fit_gaussian(arr, labs, len(CLASSES)))

        records = []
        for label in range(len(CLASSES)):
            for variant in range(n_test):
                records.append(
                    (
                        label,
                        variant,
                        vision_features[label, n_train + variant],
                        tactile_features[label, n_train + variant],
                    )
                )
        results = {}
        all_histories = {}
        for policy in ("vision", "random", "active"):
            correct, contacts, histories = [], [], []
            run_rng = np.random.default_rng(SEED + 101)
            for label, variant, vf, tf in records:
                hist = run_episode(vf, tf, v_model, touch_models, policy, run_rng)
                histories.append((label, hist))
                correct.append(hist[-1]["prediction"] == label)
                contacts.append(hist[-1]["step"])
            curve = []
            for step in range(MAX_CONTACTS + 1):
                preds = [
                    next((h for h in hist if h["step"] == step), hist[-1])["prediction"]
                    for _, hist in histories
                ]
                labels = [label for label, _ in histories]
                curve.append(float(np.mean(np.asarray(preds) == np.asarray(labels))))
            results[policy] = {
                "accuracy": float(np.mean(correct)),
                "mean_contacts": float(np.mean(contacts)),
                "accuracy_by_contacts": curve,
            }
            all_histories[policy] = histories

        save_records(args.output / "observations.csv", records, all_histories)
        active = all_histories["active"]
        i = next(
            (
                i
                for i, (cls, h) in enumerate(active)
                if h[0]["prediction"] != cls and h[-1]["prediction"] == cls
            ),
            0,
        )
        label, variant, _, _ = records[i]
        trace = active[i][1]
        test_index = n_train + variant
        render_demo(
            args.output,
            make_camera_image(label, test_index, cid),
            tactile_data[label, test_index],
            trace,
        )
        x = np.arange(MAX_CONTACTS + 1)
        fig, ax = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
        for key, title, color, style in (
            ("vision", "Vision only", "#40536a", ":s"),
            ("random", "Random", "#c45508", "--D"),
            ("active", "Active", "#007966", "-o"),
        ):
            ax.plot(
                x,
                np.array(results[key]["accuracy_by_contacts"]) * 100,
                style,
                color=color,
                lw=2.2,
                label=title,
            )
        ax.set(
            xlabel="Maximum number of contacts",
            ylabel="Accuracy (%)",
            xticks=x,
            yticks=range(50, 101, 10),
            ylim=(48, 104),
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dbe1e7")
        ax.legend(frameon=False, ncol=3, loc="lower right")
        fig.savefig(args.output / "accuracy_by_contacts.png", dpi=200)
        plt.close(fig)
        summary = {
            "task": "texture recognition from partially occluded vision and actively selected tactile contacts",
            "dataset": "procedural height-field dataset rendered by TACTO DIGIT",
            "seed": SEED,
            "classes": CLASSES,
            "train_per_class": n_train,
            "test_per_class": n_test,
            "test_episodes": len(records),
            "candidate_contacts": N_ACTIONS,
            "max_contacts": MAX_CONTACTS,
            "stop_confidence": STOP_CONFIDENCE,
            "policies": results,
            "demo": {
                "episode": f"{CLASSES[label]}-{variant + 1:02d}",
                "action_index_base": 0,
                "true_class": CLASSES[label],
                "initial_prediction": CLASSES[trace[0]["prediction"]],
                "final_prediction": CLASSES[trace[-1]["prediction"]],
                "trace": trace,
            },
            "limitations": "TACTO provides simulated tactile RGB from synthetic height fields. The external camera scene is procedurally rendered as an occluded image. This is a sensor-image simulation benchmark, not a real Touch-and-Go or ObjectFolder evaluation.",
        }
        (args.output / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        rows = ["policy,accuracy,mean_contacts," + ",".join(f"accuracy_step_{i}" for i in x)]
        for k, v in results.items():
            rows.append(
                ",".join(
                    [
                        k,
                        f"{v['accuracy']:.6f}",
                        f"{v['mean_contacts']:.6f}",
                        *(f"{q:.6f}" for q in v["accuracy_by_contacts"]),
                    ]
                )
            )
        (args.output / "results.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    k: {"accuracy": v["accuracy"], "mean_contacts": v["mean_contacts"]}
                    for k, v in results.items()
                },
                indent=2,
            )
        )
        print("Artifacts:", args.output)
    finally:
        sensor.renderer.r.delete()
        p.disconnect(cid)


if __name__ == "__main__":
    main()
