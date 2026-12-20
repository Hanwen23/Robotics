"""Reproducible closed-loop benchmark for active visual-tactile recognition.

This lightweight benchmark models a partially occluded visual cue and nine
candidate tactile probes. It learns categorical observation likelihoods from a
fixed training split, then compares random and expected-information-gain
policies on held-out simulated episodes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "active_visuotactile"
CLASSES = ["smooth", "stripes", "grid", "dots", "rough"]
N_CLASSES = len(CLASSES)
N_ACTIONS = 9
MAX_STEPS = 5
STOP_CONFIDENCE = 0.88
SEED = 20261124
ALPHA = 0.5


def normalise(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    total = values.sum(axis=-1, keepdims=True)
    return np.divide(values, total, out=np.full_like(values, 1 / values.shape[-1]), where=total > 0)


def make_world(rng: np.random.Generator):
    """Create shared label-conditioned visual and local tactile observation models."""
    partitions = []
    for action in range(N_ACTIONS):
        # Balanced bits give each candidate an interpretable pair of surface groups.
        order = rng.permutation(N_CLASSES)
        bits = np.zeros(N_CLASSES, dtype=int)
        bits[order[2:]] = 1
        partitions.append(bits)
    # The visual camera usually distinguishes the broad surface family, with
    # calibrated confusion between visually similar classes.
    visual = np.full((N_CLASSES, N_CLASSES), 0.035)
    np.fill_diagonal(visual, 0.75)
    visual[0, 1] = visual[1, 0] = 0.12
    visual[2, 3] = visual[3, 2] = 0.12
    visual[4, 2] = visual[2, 4] = 0.065
    visual = normalise(visual)
    tactile = np.zeros((N_ACTIONS, N_CLASSES, 2), dtype=float)
    for action, bits in enumerate(partitions):
        for label, bit in enumerate(bits):
            tactile[action, label, bit] = 0.91
            tactile[action, label, 1 - bit] = 0.09
    return np.asarray(partitions), visual, tactile


def draw_obs(rng, label, partitions, visual, tactile):
    v = int(rng.choice(N_CLASSES, p=visual[label]))
    ts = np.empty((N_ACTIONS,), dtype=int)
    for a in range(N_ACTIONS):
        ts[a] = rng.choice(2, p=tactile[a, label])
    return v, ts


def posterior(prior, likelihood):
    return normalise(prior * likelihood)


def action_ig(prior, likelihoods, used):
    before = -float(np.sum(prior * np.log(prior + 1e-12)))
    scores = np.full(N_ACTIONS, -np.inf)
    for a in range(N_ACTIONS):
        if used[a]:
            continue
        expected = 0.0
        for observation in range(2):
            p_obs = float(np.dot(prior, likelihoods[a, :, observation]))
            if p_obs > 0:
                after = posterior(prior, likelihoods[a, :, observation])
                expected += p_obs * -float(np.sum(after * np.log(after + 1e-12)))
        scores[a] = before - expected
    return int(np.argmax(scores))


def run_episode(
    label, visual_obs, touch_obs, vis_likelihood, touch_likelihood, policy, rng, max_steps=MAX_STEPS
):
    prior = np.full(N_CLASSES, 1 / N_CLASSES)
    p = posterior(prior, vis_likelihood[:, visual_obs])
    used = np.zeros(N_ACTIONS, dtype=bool)
    history = [
        {
            "step": 0,
            "action": None,
            "prediction": int(np.argmax(p)),
            "confidence": float(p.max()),
            "posterior": p.tolist(),
        }
    ]
    if policy == "visual":
        return history
    for step in range(1, max_steps + 1):
        action = (
            action_ig(p, touch_likelihood, used)
            if policy == "active"
            else int(rng.choice(np.flatnonzero(~used)))
        )
        used[action] = True
        obs = int(touch_obs[action])
        p = posterior(p, touch_likelihood[action, :, obs])
        history.append(
            {
                "step": step,
                "action": action,
                "observation": obs,
                "prediction": int(np.argmax(p)),
                "confidence": float(p.max()),
                "posterior": p.tolist(),
            }
        )
        if p.max() >= STOP_CONFIDENCE:
            break
    return history


def train_likelihoods(rng, partitions, episodes_per_class=900):
    """Estimate observation models from an independent simulated training split."""
    visual, tactile = make_world_likelihood(partitions)
    v_counts = np.full((N_CLASSES, N_CLASSES), ALPHA)
    t_counts = np.full((N_ACTIONS, N_CLASSES, 2), ALPHA)
    for label in range(N_CLASSES):
        for _ in range(episodes_per_class):
            v = rng.choice(N_CLASSES, p=visual[label])
            v_counts[label, v] += 1
            for action in range(N_ACTIONS):
                obs = rng.choice(2, p=tactile[action, label])
                t_counts[action, label, obs] += 1
    return normalise(v_counts), normalise(t_counts)


def make_world_likelihood(partitions):
    visual = np.full((N_CLASSES, N_CLASSES), 0.035)
    np.fill_diagonal(visual, 0.75)
    for a, b in ((0, 1), (2, 3)):
        visual[a, b] = visual[b, a] = 0.12
    visual[4, 2] = visual[2, 4] = 0.065
    visual = normalise(visual)
    tactile = np.zeros((N_ACTIONS, N_CLASSES, 2), dtype=float)
    for action, bits in enumerate(partitions):
        for label, bit in enumerate(bits):
            tactile[action, label, bit] = 0.91
            tactile[action, label, 1 - bit] = 0.09
    return visual, tactile


def summarize(episodes, policies, vis_likelihood, touch_likelihood, seed):
    rng = np.random.default_rng(seed)
    all_records = {policy: [] for policy in policies}
    for label in range(N_CLASSES):
        for _ in range(episodes):
            visual_obs = int(rng.choice(N_CLASSES, p=vis_likelihood[label]))
            touch_obs = [int(rng.choice(2, p=touch_likelihood[a, label])) for a in range(N_ACTIONS)]
            for policy in policies:
                history = run_episode(
                    label, visual_obs, touch_obs, vis_likelihood, touch_likelihood, policy, rng
                )
                all_records[policy].append((label, history))
    results = {}
    for policy, records in all_records.items():
        final_correct = []
        counts = []
        curves = []
        for true_label, history in records:
            final_correct.append(history[-1]["prediction"] == true_label)
            counts.append(history[-1]["step"])
        for step in range(MAX_STEPS + 1):
            at_step = [
                next((h for h in hist if h["step"] == step), hist[-1]) for _, hist in records
            ]
            curves.append(
                float(np.mean([h["prediction"] == y for (y, _), h in zip(records, at_step)]))
            )
        results[policy] = {
            "accuracy": float(np.mean(final_correct)),
            "mean_contacts": float(np.mean(counts)),
            "accuracy_by_contacts": curves,
            "contact_counts": {
                str(k): int(np.sum(np.asarray(counts) == k)) for k in range(MAX_STEPS + 1)
            },
        }
    return results


def render_demo(path, label, history, partitions, visual_obs, visual_likelihood):
    width, height = 1200, 690
    font_path = "/System/Library/Fonts/Hiragino Sans GB.ttc"
    try:
        title_font = ImageFont.truetype(font_path, 27)
        font = ImageFont.truetype(font_path, 19)
        small = ImageFont.truetype(font_path, 15)
    except OSError:
        title_font = font = small = ImageFont.load_default()
    frames = []
    for frame_index, current in enumerate(history):
        canvas = Image.new("RGB", (width, height), "#f4f7fb")
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (35, 24),
            "视触融合主动识别：根据不确定性选择下一次触摸",
            font=title_font,
            fill="#15283f",
        )
        draw.text(
            (38, 72),
            f"物体表面类别：{CLASSES[label]}   ·   当前阶段：{current['step']} / {MAX_STEPS}",
            font=font,
            fill="#344a60",
        )
        draw.rounded_rectangle((35, 120, 580, 550), 22, fill="white", outline="#d7e0eb", width=2)
        draw.text((58, 140), "外部相机视野（局部遮挡）", font=font, fill="#243c54")
        # A class-independent visual cue with an occluding hand-like region.
        draw.rounded_rectangle((105, 210, 500, 460), 20, fill="#d3d9de", outline="#7b8d9f", width=3)
        palette = ["#9ecae1", "#f4b183", "#a5d6a7", "#d4a5d6", "#f1d36b"]
        draw.rounded_rectangle(
            (145, 250, 455, 420), 12, fill=palette[label], outline="#60758a", width=2
        )
        # Nine candidate positions and the selected contact path.
        used_actions = [h["action"] for h in history[1 : frame_index + 1]]
        for action in range(N_ACTIONS):
            row, col = divmod(action, 3)
            x, y = 205 + col * 95, 282 + row * 50
            color = "#e7edf3"
            if action in used_actions:
                color = "#69a88f"
            if current.get("action") == action:
                color = "#e4a33d"
            draw.ellipse((x - 16, y - 16, x + 16, y + 16), fill=color, outline="#43586d", width=2)
            draw.text((x - 6, y - 11), str(action + 1), font=small, fill="#14283c")
        draw.rounded_rectangle((605, 120, 1165, 550), 22, fill="white", outline="#d7e0eb", width=2)
        draw.text((630, 140), "融合模型当前类别概率", font=font, fill="#243c54")
        probs = current["posterior"]
        for i, (name, probability) in enumerate(zip(CLASSES, probs)):
            y = 205 + i * 55
            draw.text((635, y), name, font=small, fill="#344a60")
            draw.rounded_rectangle((760, y, 1055, y + 24), 8, fill="#edf1f5")
            draw.rounded_rectangle(
                (760, y, 760 + int(295 * probability), y + 24),
                8,
                fill="#4b84b8" if i != current["prediction"] else "#2e8b70",
            )
            draw.text((1070, y), f"{probability:.0%}", font=small, fill="#344a60")
        if frame_index < len(history) - 1:
            nxt = history[frame_index + 1]["action"] + 1
            status = f"下一次接触位置：{nxt}"
        else:
            status = "达到置信度阈值或接触次数上限，输出最终判断"
        draw.rounded_rectangle((35, 580, 1165, 650), 18, fill="#e7eef6")
        draw.text(
            (58, 602),
            f"当前预测：{CLASSES[current['prediction']]}   "
            f"置信度：{current['confidence']:.0%}   {status}",
            font=font,
            fill="#193b59",
        )
        frames.append(canvas)
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=850, loop=0, optimize=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=400, help="held-out episodes per class")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    partitions, _, _ = make_world(rng)
    vis_likelihood, touch_likelihood = train_likelihoods(rng, partitions)
    results = summarize(
        args.episodes, ["visual", "random", "active"], vis_likelihood, touch_likelihood, SEED + 1
    )
    sample_rng = np.random.default_rng(SEED + 7)
    label = 2
    visual_obs = int(sample_rng.choice(N_CLASSES, p=vis_likelihood[label]))
    touches = [int(sample_rng.choice(2, p=touch_likelihood[a, label])) for a in range(N_ACTIONS)]
    demo = run_episode(
        label, visual_obs, touches, vis_likelihood, touch_likelihood, "active", sample_rng
    )
    render_demo(
        args.output / "active_demo.gif", label, demo, partitions, visual_obs, vis_likelihood
    )

    x = np.arange(MAX_STEPS + 1)
    fig, ax = plt.subplots(figsize=(8.7, 5.2), constrained_layout=True)
    for key, name, color in (
        ("visual", "Vision only", "#4778a8"),
        ("random", "Random touch", "#df9650"),
        ("active", "Information gain", "#27876d"),
    ):
        ax.plot(
            x, results[key]["accuracy_by_contacts"], marker="o", lw=2.5, label=name, color=color
        )
    ax.set(
        xlabel="Touch actions available",
        ylabel="Recognition accuracy",
        title="Active visual-tactile recognition on held-out simulated episodes",
        xticks=x,
        ylim=(0, 1),
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(args.output / "accuracy_by_contacts.png", dpi=180)
    plt.close(fig)

    summary = {
        "task": "partially occluded visual cue plus local tactile exploration",
        "simulation": "seeded categorical observation model, trained likelihoods, held-out episodes",
        "seed": SEED,
        "train_episodes_per_class": 900,
        "test_episodes_per_class": args.episodes,
        "test_episodes": args.episodes * N_CLASSES,
        "classes": CLASSES,
        "candidate_contacts": N_ACTIONS,
        "max_contacts": MAX_STEPS,
        "stop_confidence": STOP_CONFIDENCE,
        "smoothing": ALPHA,
        "policies": results,
        "demo": {
            "true_class": CLASSES[label],
            "visual_observation": CLASSES[visual_obs],
            "trace": [{**h, "prediction": CLASSES[h["prediction"]]} for h in demo],
        },
        "note": "This active-policy benchmark uses a learned synthetic observation model. The separate TACTO smoke capture validates PyBullet contact and DIGIT rendering, but the benchmark likelihoods are not trained from real TACTO pixels.",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    rows = ["policy,accuracy,mean_contacts," + ",".join(f"accuracy_step_{i}" for i in x)]
    for policy, metrics in results.items():
        rows.append(
            ",".join(
                [
                    policy,
                    f"{metrics['accuracy']:.6f}",
                    f"{metrics['mean_contacts']:.6f}",
                    *(f"{v:.6f}" for v in metrics["accuracy_by_contacts"]),
                ]
            )
        )
    (args.output / "results.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: {
                    "accuracy": v["accuracy"],
                    "mean_contacts": v["mean_contacts"],
                    "curve": v["accuracy_by_contacts"],
                }
                for k, v in results.items()
            },
            indent=2,
        )
    )
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
