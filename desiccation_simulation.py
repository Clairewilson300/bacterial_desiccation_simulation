import bpy
import numpy as np
import csv
import os

"""
Physics-based computational model of desiccation of a 3D rod-shaped cell (approximated as a cylinder with spherical ends).
The water loss is represnted by exponential volume reduction.
The deformations are created by minimising the area stretching and Helfrich bending energies.

Due to limitations in the mesh quality, the model gives a qualitative outlook on how desiccation affects a singular membrane.
It produces the animation of desiccation and a CSV file of numerical outputs.
"""

#1. Setting the parameters

R = 0.4                   
# Cell radius (micrometres)
L = 1.6                   
# Cylinder length (micrometres)

KA = 0.5                  
# Area expansion modulus (N/m)
kappa = 8.0e-20           
# Bending rigidity (J)

k = 0.025                 
# Drying rate (1/s)
final_fraction = 0.3      
# Residual volume fraction
duration = 100.0          
# Model duration (seconds)

#circular rings were created across the sphere and cylinder for the mesh. They determine the resolution.
frames = 40
# Number of simulated desiccation states
N_theta = 16
# Circumferential mesh resolution
N_body = 10
# Axial resolution of cylindrical body
N_cap = 4
# Angular resolution of hemispherical caps

# Energy minimisation parameters
relaxation_steps = 20 # Maximum number of energy minimisation iterations per frame.
step_size = 0.001 # Initial maximum vertex displacement during gradient descent.

noise_amplitude = 0.0005 # Small initial geometrical perturbation (micrometres)

energy_scale = kappa # Numerical energy scale


#2. Blender scene code

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = frames
scene.render.fps = 24

#3.Calculating inital volume and surface area

V0 = np.pi * R**2 * L + (4/3) * np.pi * R**3

A0 = 2 * np.pi * R * L + 4 * np.pi * R**2

print("Initial volume:", V0, "um^3")
print("Initial area:", A0, "um^2")

#4. Creating cylinder with spherical ends

vertices = []
faces = []
rings = []

# Left hemispherical cap
for j in range(1, N_cap + 1):

    phi = -np.pi/2 + j * np.pi/(2*N_cap)

    x = -L/2 + R * np.sin(phi)
    radius = R * np.cos(phi)

    rings.append((x, radius))

# Cylindrical body
for j in range(1, N_body + 1):

    x = -L/2 + L*j/N_body

    rings.append((x, R))

# Right hemispherical cap
for j in range(1, N_cap):

    phi = j * np.pi/(2*N_cap)

    x = L/2 + R * np.sin(phi)
    radius = R * np.cos(phi)

    rings.append((x, radius))

# Generate circular rings
for x, radius in rings:

    for j in range(N_theta):

        theta = 2*np.pi*j/N_theta

        vertices.append([
            x,
            radius*np.cos(theta),
            radius*np.sin(theta)
        ])

# Connect rings using triangles
for i in range(len(rings)-1):

    for j in range(N_theta):

        a = i*N_theta + j
        b = i*N_theta + (j+1) % N_theta
        c = (i+1)*N_theta + (j+1) % N_theta
        d = (i+1)*N_theta + j

        faces.append((a, b, c))
        faces.append((a, c, d))

# Close the two ends
left = len(vertices)
vertices.append([-L/2-R, 0, 0])

right = len(vertices)
vertices.append([L/2+R, 0, 0])

last = (len(rings)-1)*N_theta

for j in range(N_theta):

    j2 = (j+1) % N_theta

    faces.append((left, j2, j))
    faces.append((right, last+j, last+j2))

P0 = np.array(vertices, dtype=float) #initial vertex coordinates as floating-point numbers
F = np.array(faces, dtype=int) #the triangular face connectivity as integer vertex indices

#5. Surface area and volume

def area_volume(P):

    # Extract the three vertices of each triangle
    a = P[F[:, 0]]
    b = P[F[:, 1]]
    c = P[F[:, 2]]

    # Calculate total membrane surface area
    cross = np.cross(b-a, c-a)
    area = 0.5 * np.sum(np.linalg.norm(cross, axis=1))

    # Calculate enclosed membrane volume
    triple_product = np.sum(a * np.cross(b, c), axis=1)
    volume = abs(np.sum(triple_product) / 6)

    return area, volume

A_ref, V_ref = area_volume(P0) # Initial reference area and volume

#6. Helfrich bending energy

def bending_energy(P):

    i, j, l = F.T

    a = P[i]
    b = P[j]
    c = P[l]

    double_area = np.linalg.norm(
        np.cross(b-a, c-a), axis=1
    ) #Calculate twice the area of each triangle

    double_area = np.maximum(double_area, 1e-14) #impose a small positive lower bound to avoid division by zero.

    # Cotangents of triangle angles
    cot_a = np.sum(
        (b-a)*(c-a), axis=1
    ) / double_area

    cot_b = np.sum(
        (a-b)*(c-b), axis=1
    ) / double_area

    cot_c = np.sum(
        (a-c)*(b-c), axis=1
    ) / double_area

    vertex_area = np.zeros(len(P))
    lap = np.zeros_like(P)

    # Assign one-third of triangle area to each vertex
    for index in (i, j, l):

        np.add.at(
            vertex_area,
            index,
            double_area/6
        )

    # Discrete curvature from cotangent Laplacian
    for u, v, weight in [
        (j, l, cot_a),
        (i, l, cot_b),
        (i, j, cot_c)
    ]:

        contribution = weight[:, None]*(P[v]-P[u])

        np.add.at(lap, u, contribution)
        np.add.at(lap, v, -contribution)

    vertex_area = np.maximum(vertex_area, 1e-14)

    # Magnitude of this vector approximates 2H
    curvature = lap/(2*vertex_area[:, None])

    curvature_squared = np.sum(
        curvature**2, axis=1
    )

    # E_H = kappa/2 * integral[(2H)^2 dA]
    EH = 0.5*kappa*np.sum(
        curvature_squared*vertex_area
    )

    return EH

# 7. Calculating the membrane energy gradient
def energy_gradient(P):

    i, j, l = F.T

    a = P[i]
    b = P[j]
    c = P[l]

    # Triangle geometry
    U = b - a
    V = c - a

    cross = np.cross(U, V)

    D = np.maximum(
        np.linalg.norm(cross, axis=1),
        1e-14
    )

    normal = cross / D[:, None] # Calculate triangle edge vectors, double areas and surface normals required for differentiating the membrane energy.

    # Cotangent weights for current mesh
    cot_a = np.sum((b-a)*(c-a), axis=1)/D
    cot_b = np.sum((a-b)*(c-b), axis=1)/D
    cot_c = np.sum((a-c)*(b-c), axis=1)/D

    # Vertex areas and curvature numerator
    vertex_area = np.zeros(len(P))
    lap = np.zeros_like(P)

    for index in (i, j, l):
        np.add.at(vertex_area, index, D/6)

    edges = [
        (j, l, i, cot_a),
        (i, l, j, cot_b),
        (i, j, l, cot_c)
    ]

    for u, v, opposite, w in edges:

        d = P[v] - P[u]
        contribution = w[:, None]*d

        np.add.at(lap, u, contribution)
        np.add.at(lap, v, -contribution)

    vertex_area = np.maximum(
        vertex_area, 1e-14
    )

    # Gradient of Helfrich energy
    g_lap = (
        kappa/4
        * lap/vertex_area[:, None]
    )

    g_area = (
        -kappa/8
        * np.sum(lap**2, axis=1)
        / vertex_area**2
    )

    gradient = np.zeros_like(P)

    # Derivative with respect to triangle double area
    g_D = (
        g_area[i] +
        g_area[j] +
        g_area[l]
    )/6

    # Differentiate the cotangent contributions
    for u, v, opposite, w in edges:

        d = P[v] - P[u]

        g = g_lap[u] - g_lap[v]

        direct = w[:, None]*g

        np.add.at(gradient, u, -direct)
        np.add.at(gradient, v, direct)

        g_w = np.sum(g*d, axis=1)

        e1 = P[u] - P[opposite]
        e2 = P[v] - P[opposite]

        g1 = (g_w/D)[:, None]*e2
        g2 = (g_w/D)[:, None]*e1

        np.add.at(gradient, u, g1)
        np.add.at(gradient, v, g2)
        np.add.at(gradient, opposite, -g1-g2)

        g_D -= g_w*w/D

    # Area stretching energy derivative
    area = 0.5*np.sum(D)

    area_coefficient = (
        KA*1e-12*(area-A_ref)/A_ref
    )

    g_D += 0.5*area_coefficient

    # Derivatives of triangle areas
    gU = g_D[:, None]*np.cross(V, normal)
    gV = g_D[:, None]*np.cross(normal, U)

    np.add.at(gradient, j, gU)
    np.add.at(gradient, l, gV)
    np.add.at(gradient, i, -gU-gV)

    return gradient/energy_scale


# 8. Energy-driven membrane deformation

def enforce_volume(P, target_volume):

    _, volume = area_volume(P)

    if not np.isfinite(volume) or volume < 1e-10:
        raise ValueError("Invalid membrane volume")

    scale = (target_volume/volume)**(1/3)

    return P*scale


def volume_gradient(P):

    i, j, l = F.T

    a = P[i]
    b = P[j]
    c = P[l]

    gradient = np.zeros_like(P)

    signed_volume = np.sum(
        a*np.cross(b, c)
    )/6

    sign = np.sign(signed_volume)

    np.add.at(
        gradient, i, np.cross(b, c)/6
    )

    np.add.at(
        gradient, j, np.cross(c, a)/6
    )

    np.add.at(
        gradient, l, np.cross(a, b)/6
    )

    return sign*gradient


def relax_membrane(P, target_volume):

    P = enforce_volume(P, target_volume)

    for iteration in range(relaxation_steps):

        # Calculate energy gradient
        g = energy_gradient(P)
        
        if not np.all(np.isfinite(g)):
            raise ValueError("Invalid energy gradient")

        # Account for the volume constraint
        _, volume = area_volume(P)

        gV = volume_gradient(P)

        g -= (
            np.sum(g*P)/(3*volume)
        )*gV

        # Remove overall translation
        g -= np.mean(g, axis=0)

        # Normalise maximum vertex displacement
        max_gradient = np.max(
            np.linalg.norm(g, axis=1)
        )

        if max_gradient < 1e-12:
            break

        direction = -g/max_gradient

        # Current energy
        old_energy = total_energy(P)

        step = step_size
        accepted = False

        # Reduce step size if energy increases
        for attempt in range(8):

            candidate = P + step*direction

            candidate = enforce_volume(
                candidate, target_volume
            )

            new_energy = total_energy(candidate)

            if new_energy < old_energy:

                P = candidate
                accepted = True
                break

            step *= 0.5

        if not accepted:
            break

    return P

#9. Claculating total membrane energy

def total_energy(P):

    area, volume = area_volume(P)

    # Convert square micrometres into square metres
    A = area*1e-12
    A_initial = A_ref*1e-12

    # Area stretching energy
    EA = KA/(2*A_initial)*(A-A_initial)**2

    # Helfrich bending energy
    EH = bending_energy(P)
        

    return EA + EH

#10. Creating the blender mesh

mesh = bpy.data.meshes.new("MembraneMesh")

mesh.from_pydata(
    P0.tolist(),
    [],
    faces
)

mesh.update()

cell = bpy.data.objects.new(
    "Desiccating_Cell",
    mesh
)

bpy.context.collection.objects.link(cell)

bpy.context.view_layer.objects.active = cell
cell.select_set(True)

for polygon in mesh.polygons:

    polygon.use_smooth = True

# Material
material = bpy.data.materials.new("CellMembrane")
material.diffuse_color = (0.12, 0.55, 0.42, 1)

cell.data.materials.append(material)

# Shape keys store membrane deformation
cell.shape_key_add(name="Basis")

cell.data.shape_keys.use_relative = False


# 11. Simulating desiccation

V_final = final_fraction*V_ref

# Begin with the hydrated cell
P = P0.copy()

# Small reproducible initial imperfections
rng = np.random.default_rng(42)

noise = rng.normal(
    0, noise_amplitude, P.shape
)

# Initialise simulation data collection


results = []

for frame in range(1, frames+1):

    # Physical simulation time
    t = duration*(frame-1)/(frames-1)

    # Exponential volume reduction
    V_target = V_final + (
        V_ref-V_final
    )*np.exp(-k*t)

    if frame == 1:

        P = P0.copy()

    else:

        # Break perfect symmetry once
        if frame == 2:

            P += noise

        # Allow membrane to find a lower-energy shape
        P = relax_membrane(P, V_target)

#12. Calculate and store simulation outputs

    area, volume = area_volume(P)

    # Calculate energies
    EA = (
        KA/(2*A_ref)
        * (area-A_ref)**2
        * 1e-12
    )

    EH = bending_energy(P)
    
    # Calculate cell dimensions

    cell_length = np.ptp(P[:, 0])

    width_y = np.ptp(P[:, 1])
    width_z = np.ptp(P[:, 2])

    cell_width = (width_y + width_z)/2

    aspect_ratio = cell_length/cell_width

    # Calculate actual percentage volume reduction

    volume_reduction = 100*(1 - volume/V_ref)

    # Store simulation results

    results.append([
        frame,
        t,
        volume_reduction,
        cell_length,
        cell_width,
        aspect_ratio,
        volume,
        area,
        EH,
        EA
    ])

#13. Animation
    #Create Blender shape key
    key = cell.shape_key_add(
        name=f"Frame_{frame:03d}",
        from_mix=False
    )

    key.interpolation = 'KEY_LINEAR'

    key.data.foreach_set(
        "co",
        P.astype(np.float32).ravel()
    )

    # Animate the shape key
    cell.data.shape_keys.eval_time = key.frame

    cell.data.shape_keys.keyframe_insert(
        data_path="eval_time",
        frame=frame
    )

    # Print simulation results
    print(
        f"Frame: {frame} | "
        f"Time: {t:.2f} s | "
        f"Volume: {volume:.4f} um^3 | "
        f"Area: {area:.4f} um^2 | "
        f"EA: {EA:.3e} J | "
        f"EH: {EH:.3e} J"
    )



scene.frame_set(1)

print("Desiccation simulation complete.")

#14. Export simulation results to CSV

output_path = os.path.join(
    os.path.expanduser("~"),
    "simulation_results.csv"
)

with open(output_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Frame",
        "Model Time (s)",
        "Volume Reduction (%)",
        "Cell Length (um)",
        "Cell Width (um)",
        "Aspect Ratio",
        "Volume (um^3)",
        "Surface Area (um^2)",
        "Bending Energy (J)",
        "Stretching Energy (J)"
    ])

    writer.writerows(results)

print("Simulation data saved to:", output_path)