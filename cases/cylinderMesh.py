"""O-grid around a circular cylinder of diameter D = 1 centred at the origin, for cases/cylinder.cpp.

The radii grow geometrically, r_k = r_wall exp(k dtheta), so every quad has dr = r dtheta (nearly square cells, as in a
conformal polar map); the grid stops at the first ring beyond r_far. Each quad is split into two triangles with the
diagonal alternating in a checkerboard (as rampMesh with alternateDiagonals), so the mesh has no preferred direction.
Boundary: inner circle Wall, outer circle Inlet (far field).

Usage: python cylinderMesh.py <output_dir>      (writes <output_dir>/cylinder_input_mesh.bin)
"""
import sys
import numpy as np

n_theta = 320               # points around the cylinder (even, so the checkerboard closes)
r_wall = 0.5
r_far = 40.0                # far field at 80 D diameter

# Boundary types, as in BcType of mesh.h
wall, inlet, outlet = 0, 1, 2

if __name__ == "__main__":
    out_dir = sys.argv[1]
    dtheta = 2 * np.pi / n_theta
    n_r = int(np.ceil(np.log(r_far / r_wall) / dtheta)) + 1
    r = r_wall * np.exp(dtheta * np.arange(n_r))
    theta = dtheta * np.arange(n_theta)

    # node k = j * n_theta + i, ring j, angle i (counterclockwise)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    points = np.column_stack([(rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()])

    tri = []
    for j in range(n_r - 1):
        for i in range(n_theta):
            i1 = (i + 1) % n_theta
            a, b = j * n_theta + i, j * n_theta + i1                  # inner ring
            c, d = (j + 1) * n_theta + i1, (j + 1) * n_theta + i      # outer ring
            # a, b, c, d run clockwise in x, y (theta increases, then r): flipped to counterclockwise below
            if (i + j) % 2 == 0:
                tri.append([a, b, c])
                tri.append([a, c, d])
            else:
                tri.append([a, b, d])
                tri.append([b, c, d])
    tri = np.array(tri)[:, [0, 2, 1]]

    # boundary edges with the domain on the left: the wall runs clockwise, the far field counterclockwise
    b_edge, b_type = [], []
    for i in range(n_theta):
        i1 = (i + 1) % n_theta
        b_edge.append([i1, i])
        b_type.append(wall)
        b_edge.append([(n_r - 1) * n_theta + i, (n_r - 1) * n_theta + i1])
        b_type.append(inlet)
    b_edge = np.array(b_edge)
    b_type = np.array(b_type)

    # checks: all triangles counterclockwise, every node used
    p0, p1, p2 = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    signed_area = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
    print(f"rings: {n_r}, outer radius {r[-1]:.2f}, wall spacing dr = {r[1] - r[0]:.4f}, r dtheta = {r_wall * dtheta:.4f}")
    print(f"nodes: {len(points)} (used {len(np.unique(tri))}), triangles: {len(tri)}, "
          f"clockwise: {(signed_area <= 0).sum()}, boundary edges: {len(b_edge)} (wall {(b_type == wall).sum()})")

    with open(f"{out_dir}/cylinder_input_mesh.bin", "wb") as f:
        np.array([len(points), len(tri), len(b_edge)], dtype=np.int32).tofile(f)
        points.astype(np.float64).tofile(f)               # row-major (n, 2) = Eigen column-major 2 x n
        tri.astype(np.int32).tofile(f)
        b_edge.astype(np.int32).tofile(f)
        b_type.astype(np.int32).tofile(f)
    print(f"Saved {out_dir}/cylinder_input_mesh.bin")
