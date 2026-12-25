# SPDX-License-Identifier: Apache-2.0
"""Deterministic synthetic-map demonstration; no robot, model or external assets."""
import argparse
import json
from pathlib import Path

import numpy as np

from sim.v12.astar_dwa_navigation import (
    AStarDWAPlanner, Cell, ObservedGrid, Pose2D, Velocity2D, astar,
)


def run():
    grid = ObservedGrid(40, 34, .1)
    grid.fill(Cell.FREE)
    for x in range(14, 16):
        for y in range(3, 24):
            grid.set_cell((x, y), Cell.OCCUPIED)
    for x in range(14, 26):
        for y in range(22, 24):
            grid.set_cell((x, y), Cell.OCCUPIED)
    start, goal = (.65, 1.05), (3.15, 1.05)
    route = astar(grid, start, goal, clearance_m=.19)
    assert route.status == "FOUND"
    path_length = float(np.linalg.norm(np.diff(route.path, axis=0), axis=1).sum())
    unknown = ObservedGrid(40, 20, .1)
    for y in range(7, 13):
        for x in range(2, 11):
            unknown.set_cell((x, y), Cell.FREE)
    denied = astar(unknown, (.55, 1.05), (2.55, 1.05))
    assert denied.status == "GOAL_NOT_KNOWN_FREE"
    free = ObservedGrid(80, 80, .1, (-4., -4.))
    free.fill(Cell.FREE)
    tracked = AStarDWAPlanner(free, [(2., 0.)]).step(Pose2D(0., 0., 0.), Velocity2D(), 0.)
    assert tracked.status == "TRACKING" and tracked.command.vx > 0
    out = {
        "scope": "synthetic 2D planning and one local-control step; not robot execution",
        "global_plan": {"status": route.status, "path_length_m": round(path_length, 3), "waypoints": len(route.path)},
        "unknown_goal": {"status": denied.status, "waypoints": len(denied.path)},
        "open_area_first_step": {"status": tracked.status, "body_command": tracked.command.array().tolist()},
    }
    return out, grid, route.path, start, goal


def render_svg(grid, path, start, goal):
    # Explicit coordinate transform: y increases upward in the map.
    cell, left, top, rows = 13, 50, 77, 34
    def xy(p):
        return left + p[0] / .1 * cell, top + (rows - p[1] / .1) * cell
    x1, y1 = xy(start)
    x2, y2 = xy(goal)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in map(xy, path))
    items = ['<svg xmlns="http://www.w3.org/2000/svg" width="690" height="620" viewBox="0 0 690 620" role="img" aria-label="Synthetic observed-map A-star detour around L-shaped obstacle">','<rect width="690" height="620" fill="#f7f9fc"/>','<text x="50" y="35" font-family="sans-serif" font-size="22" font-weight="bold" fill="#12263a">Observed-map A* detour</text>','<text x="50" y="58" font-family="sans-serif" font-size="13" fill="#52657a">Synthetic map | 0.10 m cells | 0.19 m planner clearance</text>',f'<rect x="{left}" y="{top}" width="520" height="442" fill="#ffffff" stroke="#b5c1cf"/>']
    for y in range(rows):
        for x in range(40):
            if grid.at((x,y)) == Cell.OCCUPIED:
                items.append(f'<rect x="{left+x*cell}" y="{top+(rows-y-1)*cell}" width="{cell}" height="{cell}" fill="#455568"/>')
    items += [f'<polyline points="{pts}" fill="none" stroke="#008b9e" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>',f'<circle cx="{x1}" cy="{y1}" r="6" fill="#236bcc"/>',f'<circle cx="{x2}" cy="{y2}" r="6" fill="#c46b20"/>', f'<text x="{x1-22}" y="{y1+24}" font-family="sans-serif" font-size="12" fill="#236bcc">Start</text>',f'<text x="{x2+9}" y="{y2+3}" font-family="sans-serif" font-size="12" fill="#c46b20">Goal</text>','<rect x="50" y="543" width="17" height="17" fill="#455568"/><text x="76" y="556" font-family="sans-serif" font-size="13" fill="#12263a">Occupied</text>','<line x1="190" y1="551" x2="220" y2="551" stroke="#008b9e" stroke-width="4"/><text x="229" y="556" font-family="sans-serif" font-size="13" fill="#12263a">A* path</text>','<text x="50" y="594" font-family="sans-serif" font-size="13" fill="#52657a">Planning illustration only; no executed robot trajectory.</text>','</svg>']
    return "\n".join(items) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", type=Path, help="optional output SVG path")
    args = parser.parse_args()
    outcome, grid, path, start, goal = run()
    print(json.dumps(outcome, indent=2))
    if args.svg:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        args.svg.write_text(render_svg(grid, path, start, goal), encoding="utf-8")


if __name__ == "__main__":
    main()
