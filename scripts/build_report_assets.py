#!/usr/bin/env python3
"""Generate tracked report data and SVG figures from saved measurements."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from math_posttraining.io import read_json, write_json


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold">{title}</text>',
    ]


def build_accuracy_svg(rows: list[dict[str, object]]) -> str:
    width, height = 760, 430
    left, right, top, bottom = 78, 28, 55, 62
    plot_width = width - left - right
    plot_height = height - top - bottom
    gpu_hours = [float(row["cumulative_gpu_hours"]) for row in rows]
    accuracies = [float(row["accuracy_percent"]) for row in rows]
    minimum_x = max(0.0, min(gpu_hours) - 0.25)
    maximum_x = max(gpu_hours) + 0.25
    minimum_y = 5.0 * math.floor((min(accuracies) - 5.0) / 5.0)
    maximum_y = 100.0

    def x_position(value: float) -> float:
        return left + (value - minimum_x) / (maximum_x - minimum_x) * plot_width

    def y_position(value: float) -> float:
        return top + (maximum_y - value) / (maximum_y - minimum_y) * plot_height

    lines = svg_header(width, height, "Validation accuracy at evaluated checkpoints")
    lines.extend(
        [
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#222"/>',
            f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#222"/>',
        ]
    )
    for tick in range(int(minimum_y), int(maximum_y) + 1, 5):
        y = y_position(float(tick))
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{left-10}" y="{y+5:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{tick}%</text>')
    x_ticks = [minimum_x + index * (maximum_x - minimum_x) / 4 for index in range(5)]
    for tick in x_ticks:
        x = x_position(tick)
        lines.append(f'<text x="{x:.1f}" y="{height-bottom+24}" text-anchor="middle" font-family="sans-serif" font-size="12">{tick:.1f}</text>')
    lines.append(f'<text x="{width/2}" y="{height-14}" text-anchor="middle" font-family="sans-serif" font-size="13">Cumulative allocated GPU-hours</text>')
    lines.append(f'<text transform="translate(18 {height/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">Exact-answer accuracy</text>')
    colors = ["#2563eb", "#dc2626", "#7c3aed", "#059669"]
    for index, (row, color) in enumerate(zip(rows, colors, strict=True)):
        x = x_position(float(row["cumulative_gpu_hours"]))
        y = y_position(float(row["accuracy_percent"]))
        label_x = x + 10
        label_y = y - 10
        label_anchor = "start"
        if index >= 2:
            label_x = x - 10
            label_anchor = "end"
        if index == 3:
            label_y = y + 22
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}"/>')
        lines.append(f'<text x="{label_x:.1f}" y="{label_y:.1f}" text-anchor="{label_anchor}" font-family="sans-serif" font-size="13" fill="{color}">{row["checkpoint"]}: {float(row["accuracy_percent"]):.2f}%</text>')
    lines.append('<text x="738" y="410" text-anchor="end" font-family="sans-serif" font-size="11" fill="#555">Only completed endpoint evaluations are shown.</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_grpo_svg(gradient_norms: list[float]) -> str:
    width, height = 900, 430
    left, right, top, bottom = 68, 28, 75, 58
    plot_width = width - left - right
    plot_height = height - top - bottom
    maximum = 0.65
    lines = svg_header(width, height, "Actual GRPO reward variation and gradient norms")
    lines.append('<text x="450" y="53" text-anchor="middle" font-family="sans-serif" font-size="13">Stage 1 smoke: 0/5 mixed · fixed live check: 19/32 mixed</text>')
    lines.extend(
        [
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#222"/>',
            f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#222"/>',
        ]
    )
    for tick in [0.0, 0.2, 0.4, 0.6]:
        y = top + (maximum - tick) / maximum * plot_height
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{left-10}" y="{y+5:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{tick:.1f}</text>')
    bar_width = plot_width / len(gradient_norms) * 0.72
    for index, norm in enumerate(gradient_norms, start=1):
        x = left + (index - 0.5) / len(gradient_norms) * plot_width
        y = top + (maximum - norm) / maximum * plot_height
        color = "#7c3aed" if norm > 0 else "#cbd5e1"
        lines.append(f'<rect x="{x-bar_width/2:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{height-bottom-y:.1f}" fill="{color}"/>')
    for tick in [1, 8, 16, 24, 32]:
        x = left + (tick - 0.5) / len(gradient_norms) * plot_width
        lines.append(f'<text x="{x:.1f}" y="{height-bottom+22}" text-anchor="middle" font-family="sans-serif" font-size="12">{tick}</text>')
    lines.append(f'<text x="{width/2}" y="{height-13}" text-anchor="middle" font-family="sans-serif" font-size="13">Fixed live-check optimizer update</text>')
    lines.append(f'<text transform="translate(18 {height/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">Adapter gradient L2 norm</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="reports/followup_results.json")
    parser.add_argument("--stage1", default="reports/stage1_summary.json")
    parser.add_argument(
        "--grpo-audit",
        default="checkpoints/main_grpo_live_check/finite_training_audit.json",
    )
    parser.add_argument("--output-dir", default="reports/figures")
    parser.add_argument("--evidence-dir", default="reports/evidence")
    args = parser.parse_args()

    results = read_json(args.results)
    stage1 = read_json(args.stage1)
    events = read_json(args.grpo_audit)["events"]
    gradient_norms = [
        float(event["gradient_l2_norm"])
        for event in events
        if event.get("event") == "pre_optimizer_step"
    ]
    if len(gradient_norms) != 32:
        raise ValueError(f"expected 32 live-check gradients, found {len(gradient_norms)}")

    accuracy_rows = [
        {
            "checkpoint": "Original",
            "cumulative_gpu_seconds": results["endpoint_evaluation"]["original"]["cumulative_gpu_seconds_at_endpoint"],
            "cumulative_gpu_hours": results["endpoint_evaluation"]["original"]["cumulative_gpu_seconds_at_endpoint"] / 3600,
            "accuracy_percent": 100 * results["endpoint_evaluation"]["original"]["correctness_rate"],
        },
        {
            "checkpoint": "Main SFT",
            "cumulative_gpu_seconds": results["endpoint_evaluation"]["main_sft"]["cumulative_gpu_seconds_at_endpoint"],
            "cumulative_gpu_hours": results["endpoint_evaluation"]["main_sft"]["cumulative_gpu_seconds_at_endpoint"] / 3600,
            "accuracy_percent": 100 * results["endpoint_evaluation"]["main_sft"]["correctness_rate"],
        },
        {
            "checkpoint": "SFT to GRPO",
            "cumulative_gpu_seconds": results["endpoint_evaluation"]["main_grpo"]["cumulative_gpu_seconds_at_endpoint"],
            "cumulative_gpu_hours": results["endpoint_evaluation"]["main_grpo"]["cumulative_gpu_seconds_at_endpoint"] / 3600,
            "accuracy_percent": 100 * results["endpoint_evaluation"]["main_grpo"]["correctness_rate"],
        },
        {
            "checkpoint": "Continued SFT",
            "cumulative_gpu_seconds": results["endpoint_evaluation"]["continued_sft"]["cumulative_gpu_seconds_at_endpoint"],
            "cumulative_gpu_hours": results["endpoint_evaluation"]["continued_sft"]["cumulative_gpu_seconds_at_endpoint"] / 3600,
            "accuracy_percent": 100 * results["endpoint_evaluation"]["continued_sft"]["correctness_rate"],
        },
    ]
    reward_rows = [
        {
            "run": "Stage 1 smoke",
            "mixed_groups": stage1["grpo_smoke"]["mixed_groups"],
            "groups": stage1["grpo_smoke"]["sampled_prompt_groups"],
            "mixed_fraction": stage1["grpo_smoke"]["mixed_groups"]
            / stage1["grpo_smoke"]["sampled_prompt_groups"],
        },
        {
            "run": "Fixed live check",
            "mixed_groups": results["fixed_grpo_live_update_check"]["mixed_groups"],
            "groups": results["fixed_grpo_live_update_check"]["prompt_groups"],
            "mixed_fraction": results["fixed_grpo_live_update_check"]["mixed_groups"]
            / results["fixed_grpo_live_update_check"]["prompt_groups"],
        },
    ]
    sft_validation_rows = [
        {
            "optimizer_update": evaluation["optimizer_update"],
            "correct": evaluation["correct"],
            "examples": results["main_sft_validation_schedule"][
                "fixed_subset_examples"
            ],
            "accuracy_percent": 100 * evaluation["correctness_rate"],
            "format_valid": evaluation["format_valid"],
            "truncated": evaluation["truncated"],
            "technical_failures": evaluation["technical_failures"],
            "allocation_seconds": evaluation.get("allocation_seconds", ""),
        }
        for evaluation in results["main_sft_validation_schedule"]["evaluations"]
    ]
    gradient_rows = [
        {"update": index, "gradient_l2_norm": norm, "nonzero": int(norm > 0)}
        for index, norm in enumerate(gradient_norms, start=1)
    ]

    output_dir = Path(args.output_dir)
    evidence_dir = Path(args.evidence_dir)
    write_csv(
        output_dir / "accuracy_vs_gpu.csv",
        ["checkpoint", "cumulative_gpu_seconds", "cumulative_gpu_hours", "accuracy_percent"],
        accuracy_rows,
    )
    write_csv(
        output_dir / "reward_group_frequency.csv",
        ["run", "mixed_groups", "groups", "mixed_fraction"],
        reward_rows,
    )
    write_csv(
        output_dir / "sft_validation_schedule.csv",
        [
            "optimizer_update",
            "correct",
            "examples",
            "accuracy_percent",
            "format_valid",
            "truncated",
            "technical_failures",
            "allocation_seconds",
        ],
        sft_validation_rows,
    )
    write_csv(
        output_dir / "grpo_gradient_norms.csv",
        ["update", "gradient_l2_norm", "nonzero"],
        gradient_rows,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "accuracy_vs_gpu.svg").write_text(
        build_accuracy_svg(accuracy_rows), encoding="utf-8"
    )
    (output_dir / "grpo_signal.svg").write_text(
        build_grpo_svg(gradient_norms), encoding="utf-8"
    )
    write_json(
        evidence_dir / "grpo_live_gradients.json",
        {
            "updates": gradient_rows,
            "nonzero_updates": sum(norm > 0 for norm in gradient_norms),
            "zero_updates": sum(norm == 0 for norm in gradient_norms),
            "source": args.grpo_audit,
        },
    )


if __name__ == "__main__":
    main()
