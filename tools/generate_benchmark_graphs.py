"""Generate two deterministic, loop-free graph fixtures in Matrix Market format."""

import argparse
from pathlib import Path
from random import Random


def triangular_grid(side):
    edges = set()
    for row in range(side):
        for col in range(side):
            vertex = row * side + col
            if col + 1 < side:
                edges.add((vertex, vertex + 1))
            if row + 1 < side:
                edges.add((vertex, vertex + side))
                if col + 1 < side:
                    edges.add((vertex, vertex + side + 1))
    return edges


def degree_skewed_graph(vertices):
    rng = Random(42)
    edges = {(vertex - 1, vertex) for vertex in range(1, vertices)}
    for vertex in range(2, vertices):
        for _ in range(3):
            neighbor = int(vertex * rng.random() ** 3)
            edges.add((neighbor, vertex))
    return edges


def save(path, vertices, edges):
    with path.open("w", encoding="ascii", newline="\n") as out:
        out.write("%%MatrixMarket matrix coordinate pattern symmetric\n")
        out.write(f"{vertices} {vertices} {len(edges)}\n")
        for lo, hi in sorted(edges, key=lambda edge: (edge[1], edge[0])):
            out.write(f"{hi + 1} {lo + 1}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--side", type=int, default=256)
    args = parser.parse_args()
    if not 2 <= args.side <= 1000:
        parser.error("--side must be between 2 and 1000")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vertices = args.side ** 2
    save(args.output_dir / "triangular_grid.mtx", vertices, triangular_grid(args.side))
    save(args.output_dir / "degree_skewed.mtx", vertices, degree_skewed_graph(vertices))


if __name__ == "__main__":
    main()

