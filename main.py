#!/usr/bin/env python3
"""
Dakimakura / Body Pillow Soft Body Simulation
taichi mass-spring simulation

Run:
    .venv/Scripts/activate
    python main.py
"""

import taichi as ti
import taichi.math as tm
import math

ti.init(arch=ti.gpu)

# ---------------------------------------------------------------------------
# Simulation parameters
# ---------------------------------------------------------------------------
dt          = 1e-3          # time step
substeps    = 10            # sub-steps per frame
gravity     = tm.vec3(0, -9.8, 0)

# Pillow geometry (half-axes)
A = 0.70   # X  (length)
B = 0.22   # Z  (width)
C = 0.10   # Y  (height / thickness)

# Mass-spring material
k_struct    = 2000.0   # structural spring stiffness
k_bend      = 200.0    # bending spring stiffness
k_damp      = 8.0      # damping coefficient
mass_total  = 2.0      # total pillow mass (kg)

# Mesh resolution
NX = 36    # longitude divisions
NY = 18    # latitude divisions (rings, excl. poles)

# ---------------------------------------------------------------------------
# Generate ellipsoid mesh (CPU side)
# ---------------------------------------------------------------------------
def build_mesh(nx: int, ny: int):
    verts = []

    # south pole
    verts.append([0.0, -C, 0.0])

    # rings: near-south (phi≈π) → near-north (phi≈0)
    for i in range(ny - 1, 0, -1):
        phi = math.pi * i / ny
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(nx):
            theta = 2.0 * math.pi * j / nx
            verts.append([
                A * sp * math.cos(theta),
                C * cp,
                B * sp * math.sin(theta),
            ])

    # north pole
    verts.append([0.0, C, 0.0])

    n_rings = ny - 1
    south   = 0
    north   = len(verts) - 1
    edges   = set()

    def add_edge(a, b):
        edges.add((min(a, b), max(a, b)))

    # south cap
    for j in range(nx):
        jn = (j + 1) % nx
        add_edge(south, 1 + j)
        add_edge(south, 1 + jn)
        add_edge(1 + j, 1 + jn)

    # middle quads
    for ring in range(n_rings - 1):
        base = 1 + ring * nx
        nb   = base + nx
        for j in range(nx):
            jn = (j + 1) % nx
            add_edge(base + j,  base + jn)
            add_edge(nb   + j,  nb   + jn)
            add_edge(base + j,  nb   + j)
            add_edge(base + jn, nb   + j)   # diagonal (bending)

    # north cap
    lb = 1 + (n_rings - 1) * nx
    for j in range(nx):
        jn = (j + 1) % nx
        add_edge(north, lb + j)
        add_edge(north, lb + jn)
        add_edge(lb + j, lb + jn)

    return verts, list(edges)


verts_py, edges_py = build_mesh(NX, NY)
n_verts = len(verts_py)
n_edges = len(edges_py)
node_mass = mass_total / n_verts

print(f"[mesh] {n_verts} vertices, {n_edges} edges")

# ---------------------------------------------------------------------------
# Taichi fields
# ---------------------------------------------------------------------------
pos     = ti.Vector.field(3, dtype=ti.f32, shape=n_verts)
vel     = ti.Vector.field(3, dtype=ti.f32, shape=n_verts)
force   = ti.Vector.field(3, dtype=ti.f32, shape=n_verts)

edge_i      = ti.field(dtype=ti.i32, shape=n_edges)
edge_j      = ti.field(dtype=ti.i32, shape=n_edges)
rest_len    = ti.field(dtype=ti.f32, shape=n_edges)
stiffness   = ti.field(dtype=ti.f32, shape=n_edges)

# Sphere (interactive)
sphere_pos  = ti.Vector.field(3, dtype=ti.f32, shape=())
sphere_r    = 0.12
sphere_mass = 0.5
sphere_vel  = ti.Vector.field(3, dtype=ti.f32, shape=())

# ---------------------------------------------------------------------------
# Initialise fields
# ---------------------------------------------------------------------------
def init_fields():
    pos_np = [[v[0], v[1] + 0.55, v[2]] for v in verts_py]
    for k, p in enumerate(pos_np):
        pos[k] = p
        vel[k] = [0.0, 0.0, 0.0]

    # Classify edges by length: long diagonal → bending spring
    avg_struct = 0.0
    for (a, b) in edges_py:
        pa = tm.vec3(*pos_np[a])
        pb = tm.vec3(*pos_np[b])
        avg_struct += (pa - pb).norm()
    avg_struct /= n_edges

    for idx, (a, b) in enumerate(edges_py):
        pa = tm.vec3(*pos_np[a])
        pb = tm.vec3(*pos_np[b])
        l  = (pa - pb).norm()
        edge_i[idx]   = a
        edge_j[idx]   = b
        rest_len[idx] = l
        stiffness[idx] = k_bend if l > avg_struct * 1.4 else k_struct

    sphere_pos[None] = [0.3, 2.0, 0.0]   # dropped from above
    sphere_vel[None] = [0.0, 0.0, 0.0]

# ---------------------------------------------------------------------------
# Simulation kernels
# ---------------------------------------------------------------------------
GROUND_Y = 0.0

@ti.kernel
def compute_forces():
    for k in range(n_verts):
        force[k] = gravity * node_mass - vel[k] * k_damp

@ti.kernel
def spring_forces():
    for e in range(n_edges):
        a, b = edge_i[e], edge_j[e]
        diff = pos[a] - pos[b]
        l    = diff.norm()
        if l > 1e-6:
            f = stiffness[e] * (l - rest_len[e]) * (diff / l)
            force[a] -= f
            force[b] += f

@ti.kernel
def integrate():
    for k in range(n_verts):
        vel[k] += (force[k] / node_mass) * dt
        pos[k] += vel[k] * dt
        # ground collision
        if pos[k].y < GROUND_Y:
            pos[k].y = GROUND_Y
            if vel[k].y < 0:
                vel[k].y *= -0.2
            vel[k].x *= 0.85
            vel[k].z *= 0.85

@ti.kernel
def sphere_collide():
    sr  = ti.cast(sphere_r, ti.f32)
    sp  = sphere_pos[None]
    for k in range(n_verts):
        d = pos[k] - sp
        dist = d.norm()
        if dist < sr + 0.01 and dist > 1e-6:
            n  = d / dist
            penetration = sr + 0.01 - dist
            pos[k] += n * penetration
            rel_vel = vel[k] - sphere_vel[None]
            if rel_vel.dot(n) < 0:
                vel[k] -= rel_vel.dot(n) * n * 1.2

@ti.kernel
def update_sphere():
    sv = sphere_vel[None]
    sp = sphere_pos[None]
    sv += gravity * dt
    sp += sv * dt
    # ground
    if sp.y - sphere_r < GROUND_Y:
        sp.y = GROUND_Y + sphere_r
        if sv.y < 0:
            sv.y *= -0.4
        sv.x *= 0.8
        sv.z *= 0.8
    sphere_pos[None] = sp
    sphere_vel[None] = sv

def step():
    for _ in range(substeps):
        compute_forces()
        spring_forces()
        integrate()
        sphere_collide()
        update_sphere()

# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
WINDOW_W, WINDOW_H = 1280, 720

def build_index_buffer(nx, ny):
    """Triangle index buffer for surface rendering."""
    indices = []
    n_rings = ny - 1

    # south cap
    for j in range(nx):
        jn = (j + 1) % nx
        indices += [0, 1 + j, 1 + jn]

    # middle quads
    for ring in range(n_rings - 1):
        base = 1 + ring * nx
        nb   = base + nx
        for j in range(nx):
            jn = (j + 1) % nx
            indices += [base + j, nb + j,   base + jn]
            indices += [base + jn, nb + j,  nb + jn]

    # north cap
    north = 2 + (n_rings - 1) * nx - 1   # = n_verts - 1 when built above
    # recompute correctly
    north = n_verts - 1
    lb = 1 + (n_rings - 1) * nx
    for j in range(nx):
        jn = (j + 1) % nx
        indices += [north, lb + jn, lb + j]

    return indices

def main():
    init_fields()

    window  = ti.ui.Window("抱き枕 Soft Body", (WINDOW_W, WINDOW_H), vsync=True)
    canvas  = window.get_canvas()
    scene   = window.get_scene()
    camera  = ti.ui.Camera()

    camera.position(2.2, 1.2, 2.2)
    camera.lookat(0, 0.3, 0)
    camera.up(0, 1, 0)

    # Build index buffer for surface triangles
    idx = build_index_buffer(NX, NY)
    indices_field = ti.field(dtype=ti.i32, shape=len(idx))
    for k, v in enumerate(idx):
        indices_field[k] = v

    # Sphere visualisation helper
    sphere_vis_pos = ti.Vector.field(3, dtype=ti.f32, shape=1)
    sphere_vis_r   = ti.field(dtype=ti.f32, shape=1)
    sphere_vis_r[0] = sphere_r

    print()
    print("==============================================")
    print("  Dakimakura Soft Body Simulation  (taichi)")
    print("==============================================")
    print("  Drag  : rotate camera")
    print("  Scroll: zoom")
    print("  ESC   : quit")
    print("==============================================")
    print()

    frame = 0
    while window.running:
        step()

        sphere_vis_pos[0] = sphere_pos[None]

        camera.track_user_inputs(window, movement_speed=0.05, hold_key=ti.ui.LMB)
        scene.set_camera(camera)
        scene.ambient_light((0.4, 0.4, 0.4))
        scene.point_light(pos=(2, 3, 2), color=(1, 1, 1))
        scene.point_light(pos=(-2, 2, -1), color=(0.5, 0.5, 0.6))

        # Pillow surface (pink)
        scene.mesh(
            pos,
            indices=indices_field,
            color=(1.0, 0.78, 0.85),
            two_sided=True,
        )

        # Sphere (blue)
        scene.particles(sphere_vis_pos, radius=sphere_r, color=(0.35, 0.55, 0.95))

        canvas.scene(scene)

        # Ground plane quad (grey)
        canvas.set_background_color((0.15, 0.15, 0.18))

        window.show()
        frame += 1

if __name__ == "__main__":
    main()
