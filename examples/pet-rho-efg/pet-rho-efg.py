r"""
Nuclear quadrupole couplings from a machine-learned electron density
====================================================================

:Authors: Paolo Pegolo `@ppegolo <https://github.com/ppegolo>`_

The electric field gradient (EFG) at a nucleus is the curvature of the electrostatic
potential that that nucleus feels. It couples to the quadrupole moment of nuclei with
spin :math:`I \geq 1`, and splits the lines of rotational, nuclear quadrupole resonance,
quadrupolar NMR and Mössbauer spectra. Since it depends only on the electron density and
on the nuclei, a model that predicts the density can be used to compute the EFG.

This makes the EFG a demanding test for a machine-learned density. A density model is
usually checked on quantities such as the electrostatic potential around a molecule or
its dipole moment. These depend on the density away from the nuclei, where it is
smooth, while the EFG depends on its shape within a fraction of an ångström of one
nucleus.
At the same time, it is one of the most precisely measured properties of
a molecule: rotational spectra of gas-phase molecules give the quadrupole couplings,
which are proportional to the EFG, to a few kHz out of several MHz.

In this recipe we compute the EFG from the density predicted by PET-:math:`\rho`-OMol25
and put it to this test. In pyridine, the predicted deuterium coupling agrees with
experiment, while the nitrogen one is about a third too small; we trace the difference
to the auxiliary basis on which the model is trained, and find the same pattern in
twelve small molecules. The model and `qpet
<https://github.com/ppegolo/qpet>`_ are introduced in the `PET-ρ-OMol25 recipe
<https://atomistic-cookbook.org/examples/pet-rho-omol25/pet-rho-omol25.html>`__.
"""

# %%

import io
import time

import ase.io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import py3Dmol
from IPython.display import HTML
from metatomic.torch.o3 import SymmetrizedModel
from pyscf import gto
from qpet import CubeGrid, DensityModel, RIDensity, build_mole
from skimage.measure import marching_cubes

# %%
# The electric field gradient
# ---------------------------
#
# For nuclear charges :math:`Z_J` at :math:`\mathbf{R}_J` and electron density
# :math:`\rho`, the electrostatic potential is, in atomic units,
#
# .. math::
#
#    V(\mathbf{r}) = \sum_J \frac{Z_J}{|\mathbf{r} - \mathbf{R}_J|}
#    - \int \frac{\rho(\mathbf{r}')}{|\mathbf{r} - \mathbf{r}'|} \, d\mathbf{r}' \;,
#
# and the EFG at nucleus :math:`I` is :math:`V_{\alpha\beta} = \partial_\alpha
# \partial_\beta V` at :math:`\mathbf{R}_I`, without the term of nucleus :math:`I`
# itself. A nucleus with spin :math:`I \geq 1` has a quadrupole moment :math:`Q`: its
# charge is slightly elongated (:math:`Q > 0`) or flattened (:math:`Q < 0`) along its
# spin, so its energy depends on how the spin is oriented with respect to the curvature
# of the potential. The trace of the EFG, :math:`4\pi\rho(\mathbf{R}_I)`, shifts all
# orientations equally, so only the traceless part matters, and the interaction is
#
# .. math::
#
#    \hat{H}_Q = \frac{1}{2I(2I-1)} \sum_{\alpha\beta} \chi_{\alpha\beta} \left[
#    \tfrac{3}{2} \left( \hat{I}_\alpha \hat{I}_\beta + \hat{I}_\beta \hat{I}_\alpha
#    \right) - \delta_{\alpha\beta} \hat{I}^2 \right] \;, \qquad
#    \chi_{\alpha\beta} = \frac{eQ V_{\alpha\beta}}{h} \;,
#
# where :math:`\chi` is the nuclear quadrupole coupling tensor. In a rotating molecule,
# the nuclear spin couples to the rotation through this term, and each rotational line
# splits into a few hyperfine components. Their spacings give :math:`\chi` in the frame
# of the principal axes of inertia :math:`(a, b, c)` of the molecule, often to better
# than 0.1%. These are measurements on isolated molecules, the same setting in which
# PET-ρ-OMol25 is trained, so they can be compared with its predictions without any
# model of the environment. To convert the EFG into couplings we use the quadrupole
# moments of `Pyykkö (2018) <https://doi.org/10.1080/00268976.2018.1426131>`_; 1 a.u.
# of EFG times 1 b gives 234.96 MHz.

CHI_AU = 234.9647  # MHz per barn and atomic unit of field gradient
# quadrupole moments (b) of 2H, 14N, 17O and 35Cl
Q = {"H": 0.00286, "N": 0.02044, "O": -0.02558, "Cl": -0.08165}
ISOTOPE = {"H": "²H", "N": "¹⁴N", "O": "¹⁷O", "Cl": "³⁵Cl"}


def inertial_axes(atoms):
    """Principal axes of inertia a, b, c (rows), by increasing moment."""
    moments, axes = atoms.get_moments_of_inertia(vectors=True)
    return axes[np.argsort(moments)]


# %%
# The EFG of a fitted density
# ---------------------------
#
# The model's prediction is :math:`\rho(\mathbf{r}) = \sum_k c_k \chi_k(\mathbf{r})`,
# with the Gaussian functions of the ``def2-universal-jfit`` basis. The electronic EFG
# is then linear in the coefficients,
#
# .. math::
#
#    V^{\mathrm{el}}_{\alpha\beta}(\mathbf{R}_I) = - \sum_k c_k \, \partial_\alpha
#    \partial_\beta \int \frac{\chi_k(\mathbf{r}')}{|\mathbf{R} - \mathbf{r}'|} \,
#    d\mathbf{r}' \bigg|_{\mathbf{R} = \mathbf{R}_I} \;,
#
# a sum of analytic two-centre Coulomb integrals between :math:`\chi_k` and a point
# charge on the nucleus. The contribution of the other nuclei is :math:`\sum_{J \neq I}
# Z_J (3 d_{J\alpha} d_{J\beta} - d_J^2 \delta_{\alpha\beta}) / d_J^5`, with
# :math:`\mathbf{d}_J = \mathbf{R}_J - \mathbf{R}_I`. We keep the terms of each function
# and nucleus separate, to see later where the EFG comes from.


def gradient_terms(rho, site):
    """Second derivatives of the potential at nucleus ``site`` (a.u.), as the terms of
    each auxiliary function, shape (3, 3, naux), and of each nucleus, (natm, 3, 3)."""
    auxmol = rho.auxmol

    # electrons: second derivatives of the Coulomb integral between each function and
    # a unit point charge placed on the nucleus, times the coefficient of the function
    charge = gto.fakemol_for_charges(auxmol.atom_coord(site)[None])
    integrals = gto.mole.intor_cross("int2c2e_ipip1", auxmol, charge).reshape(3, 3, -1)
    electrons = -integrals * rho.coeffs

    # nuclei: point charges Z_J at d_J = R_J - R_I, with nucleus I itself left out
    d = auxmol.atom_coords() - auxmol.atom_coord(site)
    distance = np.linalg.norm(d, axis=1)
    distance[site] = 1.0  # any non-zero value: this term has zero charge
    charges = auxmol.atom_charges().astype(float)
    charges[site] = 0.0
    outer = d[:, :, None] * d[:, None, :]
    diagonal = (distance**2)[:, None, None] * np.eye(3)
    nuclei = (charges / distance**5)[:, None, None] * (3 * outer - diagonal)
    return electrons, nuclei


def function_labels(auxmol):
    """Atom and angular momentum of each auxiliary function."""
    atom, l = [], []
    for shell in range(auxmol.nbas):
        n = auxmol.bas_nctr(shell) * (2 * auxmol.bas_angular(shell) + 1)
        atom += [auxmol.bas_atom(shell)] * n
        l += [auxmol.bas_angular(shell)] * n
    return np.array(atom), np.array(l)


def traceless(v):
    """Symmetric, traceless part of a 3x3 tensor."""
    v = 0.5 * (v + v.T)
    return v - np.eye(3) * np.trace(v) / 3


# %%
# The :math:`s` functions on the nucleus only contribute to the (large) trace, so we
# skip them.


def efg(rho, site):
    """Traceless EFG tensor (a.u.) at nucleus ``site`` of a density on an aux basis."""
    electrons, nuclei = gradient_terms(rho, site)
    atom, l = function_labels(rho.auxmol)
    on_site_s = (atom == site) & (l == 0)
    total = electrons[:, :, ~on_site_s].sum(axis=-1) + nuclei.sum(axis=0)
    return traceless(total)


def coupling(rho, atoms, site):
    """Quadrupole coupling tensor (MHz) at ``site`` in the inertial frame of ``atoms``."""
    mhz_per_au = Q[atoms.get_chemical_symbols()[site]] * CHI_AU
    axes = inertial_axes(atoms)
    # rotate the tensor from the Cartesian frame to the (a, b, c) frame
    return mhz_per_au * axes @ efg(rho, site) @ axes.T


# %%
# Pyridine
# --------
#
# Pyridine has two nuclei that make an interesting pair. Nitrogen carries a lone pair
# in the plane of the ring and contributes one electron to the :math:`\pi` system, so
# the density around it is anisotropic in all three directions and its EFG is far from
# axial. The hydrogen opposite to it (atom 10), measured as deuterium in 4-D-pyridine,
# sits at the end of an ordinary C--H bond. Both couplings were measured in the same
# study.
#
# We load the structures of the molecules, with the isotope masses of the species that
# was measured, and the experimental couplings. Next to these are two references at the
# level of the training set (ωB97M-V/def2-TZVPD): the DFT density itself, and its fit
# on ``def2-universal-jfit`` (RI fit). The model is trained to
# reproduce the fit, so the fit is the best that it can do, and comparing the three
# tells us whether a discrepancy comes from the model or from the basis.

frames = {atoms.info["name"]: atoms for atoms in ase.io.read("data/molecules.xyz", ":")}
reference = pd.read_csv("data/couplings.csv")

model = DensityModel.from_release("pet-rho-omol", size="l")

atoms = frames["pyridine"]
mol = build_mole(atoms.get_chemical_symbols(), atoms.positions, basis="def2-svp")

start = time.perf_counter()
rho = model.predict(mol).rho
print(f"prediction took {time.perf_counter() - start:.2f} s")

chi_n = coupling(rho, atoms, 0)
chi_d = coupling(rho, frames["4-D-pyridine"], 10)
print("14N coupling tensor in the (a, b, c) frame (MHz):")
print(np.array2string(chi_n, precision=4, suppress_small=True))
print("2H coupling tensor (MHz):")
print(np.array2string(chi_d, precision=4, suppress_small=True))

# %%
# The :math:`a` axis is the :math:`C_2` axis of the molecule, through N and atom 10,
# and :math:`c` is normal to the ring, so by symmetry both tensors should be diagonal
# in this frame. The off-diagonal elements are small but not zero: in PET, rotational
# symmetry is learned from data instead of being built in, so the prediction breaks the
# symmetry of the molecule slightly. The prediction can be made equivariant by
# averaging it over rotations and inversions :math:`\hat{R}` of the structure
# :math:`A`, rotating each prediction back,
#
# .. math::
#
#    \bar{c}^i_{nlm}(A) = \sum_q w_q \sum_{m'} D^l_{mm'}(\hat{R}_q^{-1}) \,
#    c^i_{nlm'}(\hat{R}_q A) \;,
#
# where :math:`D^l` are the Wigner matrices (with a factor :math:`(-1)^l` for improper
# operations) and :math:`(\hat{R}_q, w_q)` a quadrature over :math:`O(3)`. The average
# is equivariant up to the parts of the prediction that vary with orientation faster
# than the quadrature resolves; for coefficients up to :math:`l = 4`,
# ``SymmetrizedModel`` (in ``metatomic.torch.o3``) uses a quadrature of degree 9 by
# default. It wraps the model with this average, and a ``DensityModel`` can be built on
# the wrapped model.

_, l = function_labels(rho.auxmol)
symmetrized = DensityModel(
    SymmetrizedModel.wrap(
        model.backend.model, max_angular_momentum_target=int(l.max())
    ),
    aux_basis=model.aux_basis,
    heads=model.heads,
)

start = time.perf_counter()
rho_sym = symmetrized.predict(mol).rho
print(f"symmetrized prediction took {time.perf_counter() - start:.1f} s")

chi_n_sym = coupling(rho_sym, atoms, 0)
chi_d_sym = coupling(rho_sym, frames["4-D-pyridine"], 10)
print(np.array2string(chi_n_sym, precision=4, suppress_small=True))

off_diagonal = ~np.eye(3, dtype=bool)
for name, chi, chi_sym in (("14N", chi_n, chi_n_sym), ("2H", chi_d, chi_d_sym)):
    plain = np.abs(chi[off_diagonal]).max()
    symm = np.abs(chi_sym[off_diagonal]).max()
    print(f"{name}: largest off-diagonal {plain:.4f} MHz, {symm:.4f} MHz symmetrized")

# %%
# The symmetrized tensors are diagonal, at the cost of evaluating the model on many
# rotated copies of the structure. We compare their diagonal with experiment and with
# the two references.

rows = reference[reference.species.isin(["pyridine", "4-D-pyridine"])].copy()
rows.insert(0, "nucleus", np.where(rows.species == "pyridine", "¹⁴N", "²H"))
rows["PET-ρ"] = np.concatenate([np.diag(chi_n), np.diag(chi_d)])
rows["PET-ρ, symm."] = np.concatenate([np.diag(chi_n_sym), np.diag(chi_d_sym)])
print(rows.drop(columns="species").set_index(["nucleus", "axis"]).round(3))

# %%
# The two nuclei tell different stories. For deuterium, the model, the fit and DFT all
# agree with experiment within about 10%, signs included. For nitrogen, the model again
# reproduces the fit within 1%, but now the fit itself is off: it recovers only 62% of
# the DFT :math:`\chi_{aa}` and 37% of :math:`\chi_{bb}`. In other words, the model has
# learned what it was asked to learn, and the error lies in the basis it learned on. To
# see why the basis is adequate for one nucleus and not for the other, we look at the
# EFG around each of them.
#
# Visualizing the EFG
# -------------------
#
# Around nucleus :math:`I`, the traceless EFG gives the anisotropic quadratic part of
# the potential, :math:`\tfrac{1}{2} r^2 \, \hat{\mathbf{n}}^T V \hat{\mathbf{n}}` along
# the direction :math:`\hat{\mathbf{n}}`. We draw it as a surface at distance
# proportional to :math:`|\hat{\mathbf{n}}^T V \hat{\mathbf{n}}|` from each nucleus, red
# where the potential curves up and blue where it curves down. Computing the EFG takes
# a few milliseconds per nucleus, so we draw it on all of them.

BOHR = 0.529177210903  # Å


def view_of(atoms):
    """py3Dmol view of the atoms as balls and sticks."""
    xyz = io.StringIO()
    ase.io.write(xyz, atoms, format="xyz")
    view = py3Dmol.view(width=600, height=450)
    view.addModel(xyz.getvalue(), "xyz")
    view.setStyle({"stick": {"radius": 0.06}, "sphere": {"scale": 0.08}})
    for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions):
        view.addLabel(
            symbol,
            {
                "position": dict(zip("xyz", position.tolist())),
                "screenOffset": {"x": 10, "y": -10},
                "fontSize": 12,
                "fontColor": "black",
                "backgroundColor": "white",
                "backgroundOpacity": 0.6,
            },
        )
    return view


def xyz_dicts(points):
    return [dict(zip("xyz", p)) for p in np.round(points, 3).tolist()]


def efg_glyph(v, center, scale, n=40):
    """py3Dmol shape of r(n) = scale |n.V.n| around ``center`` (Å), colored by sign."""
    # unit vectors n on a (theta, phi) grid over the sphere
    theta, phi = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n))
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    directions = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    # curvature n.V.n along each direction, which sets the radius of the surface
    curvature = np.einsum("pa,ab,pb->p", directions, v, directions)
    points = center + scale * np.abs(curvature)[:, None] * directions

    # two triangles for each square of the grid, joining neighbouring points
    i, j = np.meshgrid(np.arange(2 * n - 1), np.arange(n - 1), indexing="ij")
    k = (i * n + j).ravel()
    faces = np.stack([k, k + 1, k + n, k + 1, k + n + 1, k + n], axis=-1).reshape(-1, 3)

    # vertex normals, for shading: sum of the normals of the adjacent triangles,
    # pointing outwards
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    normals = np.zeros_like(points)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], np.cross(b - a, c - a))
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
    outwards = np.sum(normals * directions, axis=1, keepdims=True)
    normals *= np.sign(outwards + 1e-12)

    return {
        "vertexArr": xyz_dicts(points),
        "normalArr": xyz_dicts(normals),
        "faceArr": faces.ravel().tolist(),
        "color": ["#d62728" if value > 0 else "#1f77b4" for value in curvature],
        "opacity": 0.9,
    }


view = view_of(atoms)
for site, position in enumerate(atoms.positions):
    view.addCustom(efg_glyph(efg(rho_sym, site), position, scale=0.6))
view.zoomTo()
HTML(
    view._make_html()
    + """<div style="font: 12px sans-serif">size: 0.6 Å per a.u. &nbsp;
    <span style="color: #d62728">■</span> positive &nbsp;
    <span style="color: #1f77b4">■</span> negative curvature</div>"""
)

# %%
# At each hydrogen the EFG is nearly axial, pointing along the C--H bond: what the
# proton feels is mostly the bond and the carbon at its other end. At nitrogen the
# glyph is about twice as large and clearly non-axial, with a blue lobe along the
# :math:`C_2` axis and a red one normal to the ring, which suggests that here the EFG
# comes from the density of nitrogen itself.
#
# The density near the nucleus
# ----------------------------
#
# To see which part of the density the EFG depends on, consider a function
# :math:`R(r) Y_{lm}(\hat{\mathbf{r}})` on nucleus :math:`I`, whose potential is
#
# .. math::
#
#    \phi(\mathbf{r}) = \frac{4\pi}{2l+1} Y_{lm}(\hat{\mathbf{r}}) \left[
#    \frac{1}{r^{l+1}} \int_0^r R(r') \, r'^{l+2} \, dr' + r^l \int_r^\infty R(r') \,
#    r'^{1-l} \, dr' \right] \;.
#
# Near the nucleus the second term dominates, and the second derivatives of :math:`r^l
# Y_{lm}` at :math:`r = 0` vanish unless :math:`l = 2` (or :math:`l = 0`, for the
# trace). So, among the functions on the nucleus, only those with :math:`l = 2`
# contribute, each weighted by
#
# .. math::
#
#    \frac{4\pi}{5} \int_0^\infty \frac{R(r)}{r^3} \, r^2 \, dr \;:
#
# the on-site part of the EFG measures the quadrupolar density around the nucleus,
# weighted by :math:`1/r^3`. The functions on the other atoms and the other nuclei
# contribute terms that decay as :math:`1/d^3` or faster. Splitting the EFG of
# pyridine in this way confirms the picture of the glyphs:

atom, l = function_labels(rho_sym.auxmol)
for site, name in ((0, "N"), (10, "H")):
    electrons, _ = gradient_terms(rho_sym, site)
    on_site_d = (atom == site) & (l == 2)
    from_d = traceless(electrons[:, :, on_site_d].sum(axis=-1))
    share = from_d[0, 0] / efg(rho_sym, site)[0, 0]
    print(f"{name} d functions: {share:.0%} of V_aa")

# %%
# At hydrogen, the EFG comes from the density of the C--H bond and from the carbon
# nucleus, about 1 Å away, which the fit describes well; the on-site :math:`d`
# functions reduce it by about a quarter. At nitrogen, it comes
# from the :math:`d` functions on nitrogen, which describe the anisotropy of its lone
# pair and :math:`\pi` density close to the nucleus. Below is the density of these
# functions alone, with excess in red and deficit in blue.


def isosurface_shape(density, center, level, color, half_width=1.5, spacing=0.03):
    """py3Dmol shape of an isosurface of a density on a cube around ``center`` (Å)."""
    grid = CubeGrid.enclosing(
        center[None] / BOHR, padding=half_width / BOHR, spacing=spacing / BOHR
    )
    vertices, faces, normals, _ = marching_cubes(grid.sample(density), level=level)
    return {
        "vertexArr": xyz_dicts((grid.origin + vertices @ grid.axes) * BOHR),
        "normalArr": xyz_dicts(-normals),
        "faceArr": faces.ravel().tolist(),
        "color": color,
        "opacity": 0.8,
    }


# keep only the coefficients of the d functions on nitrogen (atom 0)
d_coeffs = np.where((atom == 0) & (l == 2), rho_sym.coeffs, 0.0)
d_density = RIDensity(rho_sym.auxmol, d_coeffs, nuclei=False).density
view = view_of(atoms)
for level, color in ((0.01, "#d62728"), (-0.01, "#1f77b4")):
    view.addCustom(isosurface_shape(d_density, atoms.positions[0], level, color))
view.zoomTo()
view.zoom(2.0)
view.rotate(-60, "x")
HTML(
    view._make_html()
    + """<div style="font: 12px sans-serif">
    <span style="color: #d62728">■</span> +0.01 a.u. &nbsp;
    <span style="color: #1f77b4">■</span> &minus;0.01 a.u.</div>"""
)

# %%
# Because of the :math:`1/r^3` weight, the EFG at nitrogen depends on these functions
# closest to the nucleus, including the polarization of the 1s core.
# ``def2-universal-jfit`` was designed for Coulomb energies, which are
# insensitive to this region, and has no :math:`d` functions tight enough to describe
# it, which is why the fit, and the model trained on it, underestimate the coupling at
# nitrogen. The same holds for heavier nuclei: on the iron sites of the OMol25 test set
# (`preprint <https://arxiv.org/abs/2611.34732>`_), adding three tight :math:`d`
# functions reduces the error of the fitted :math:`^{57}\mathrm{Fe}` Mössbauer
# quadrupole splitting from 0.89 to 0.24 mm/s. For a model trained on a basis with
# tight functions, the EFG is computed exactly as above.
#
# Twelve molecules
# ----------------
#
# Is pyridine typical? The argument above predicts that any nucleus whose EFG comes
# from its own valence shell, as for the lone pair of nitrogen or the :math:`p` shells
# of oxygen and chlorine, should be underestimated, while deuterium should be fine. We
# check this on all the molecules in the data set: :math:`^{14}\mathrm{N}` in ammonia,
# hydrogen cyanide, acetonitrile and pyridine, :math:`^{35}\mathrm{Cl}` in hydrogen
# chloride, chloromethane and chlorobenzene, :math:`^{17}\mathrm{O}` in water, and
# :math:`^{2}\mathrm{H}` in DCN, 4-D-pyridine, D₂O and HDO. The reference of each
# experimental value is stored with the structure. Since symmetrization changes the
# couplings of pyridine by less than 0.2%, we use the plain model, which is about 30
# times faster.

predicted, nuclei = [], []
for name, atoms in frames.items():
    site = atoms.info["probe"]  # index of the measured nucleus
    mol = build_mole(atoms.get_chemical_symbols(), atoms.positions, basis="def2-svp")
    chi = coupling(model.predict(mol).rho, atoms, site)
    # one row per measured diagonal element, in the order of the reference table
    for axis in reference[reference.species == name].axis:
        i = "abc".index(axis)
        predicted.append(chi[i, i])
        nuclei.append(ISOTOPE[atoms.get_chemical_symbols()[site]])

population = reference.assign(model=predicted)
population.insert(1, "nucleus", nuclei)
print(population.round(3).to_string(index=False))

# %%
# We plot each coupling relative to its experimental value.

labels = population.species + " " + population.nucleus + " " + population.axis
fig, ax = plt.subplots(figsize=(7, 3.5), dpi=200, constrained_layout=True)
x = np.arange(len(population))
ax.axhline(1, color="0.7", lw=1)
for key, label, style in (
    ("dft", "DFT", dict(marker="s", color="0.4", mfc="none")),
    ("ri", "RI fit", dict(marker="o", color="C1", mfc="none")),
    ("model", "PET-ρ", dict(marker="x", color="C0")),
):
    ax.plot(x, population[key] / population.exp, ls="", label=label, **style)
ax.set_xticks(x, labels, rotation=90, fontsize=8)
ax.set_ylabel(r"$\chi / \chi_\mathrm{exp}$")
ax.legend(frameon=False, ncol=3, loc="upper left")
plt.show()

ratios = population[["dft", "ri", "model"]].div(population.exp, axis=0)
print(ratios.groupby(population.nucleus).median().round(2))

# %%
# The plot splits cleanly into two groups. For :math:`^{2}\mathrm{H}`, the model sits
# with DFT near the line, with a median ratio of 1.07. For :math:`^{14}\mathrm{N}`,
# :math:`^{17}\mathrm{O}` and :math:`^{35}\mathrm{Cl}`, the model drops to a median of
# 0.64 to 0.74 while DFT stays within 12% of experiment. Across all 24 couplings the
# crosses sit on the circles: the model reproduces the RI fit within 2%, so for these
# molecules the remaining error is entirely in the auxiliary basis. On a basis with
# tight functions the fit can approach DFT, as for iron above; a model trained on such
# a basis would then be limited by learning instead, and its EFG is computed exactly
# as in this recipe.
#
# A molecular crystal: ice Ih
# ---------------------------
#
# In solids, quadrupole couplings are measured by NQR and solid-state NMR, and they
# report on the environment of a nucleus: hydrogen bonds, for instance, change them a
# lot. Ice is the textbook case. The :math:`^{2}\mathrm{H}` coupling of D₂O drops from
# 308 kHz in the gas (`Bluyssen et al., 1967
# <https://physics.nist.gov/PhysRefData/MolSpec/Triatomic/Html/Tables/H2O.html>`_) to
# 213--216 kHz in ice Ih (`Waldstein et al., 1964 <https://doi.org/10.1063/1.1725740>`_),
# and the :math:`^{17}\mathrm{O}` coupling from 10.1 to 6.5 MHz (Edmonds and Zussman,
# Phys. Lett. A, 1972). Since deuterium is well described by the model, ice is a good
# place to see whether it captures such a change.
#
# For a crystal of neutral molecules, the EFG can be computed with the tools above. The
# field gradient of a whole neutral molecule decays at least as :math:`1/d^4` with its
# distance :math:`d`, so the lattice sum converges in real space if it runs over whole
# molecules: we predict the density of the periodic cell, and sum the contributions of
# all the molecules whose oxygen is within :math:`R_c` of the oxygen of the probed
# molecule.
#
# The cell holds 128 molecules with the oxygen lattice and the proton disorder of ice Ih,
# generated with `GenIce <https://github.com/vitroid/GenIce>`_, and the D positions
# relaxed with `PET-OMol <https://huggingface.co/lab-cosmo/upet>`_, which is trained on
# the same OMol25 data. The gas-phase molecule is relaxed in the same way, so that both
# geometries are equilibrium structures at the same level. For a periodic cell, we use
# the projection that fixes the electron count of each atom separately
# (``normalize="coulomb_atom"``), which does not depend on how the atoms are wrapped
# into the cell.

ice = ase.io.read("data/ice_ih.xyz")
gas = ase.io.read("data/d2o.xyz")
periodic = DensityModel(
    model.backend.model,
    aux_basis=model.aux_basis,
    heads=model.heads,
    normalize="coulomb_atom",
)

start = time.perf_counter()
mol = build_mole(ice.get_chemical_symbols(), ice.positions, basis="def2-svp")
rho_ice = periodic.predict(mol, cell=ice.cell.array / BOHR).rho
print(f"prediction for {len(ice)} atoms took {time.perf_counter() - start:.1f} s")


def molecules_around(rho, atoms, molecule, cutoff):
    """Density of the whole molecules (O, D, D) whose O is within ``cutoff`` (Å) of the O
    of ``molecule``, which comes first, from the coefficients predicted for the cell."""
    oxygens = atoms.positions[::3]

    # lattice translations, enough of them to reach the cutoff in every direction
    n = int(np.ceil(cutoff / np.linalg.norm(atoms.cell, axis=1).min())) + 1
    steps = range(-n, n + 1)
    translations = np.array([[i, j, k] for i in steps for j in steps for k in steps])
    translations = translations @ atoms.cell.array

    # periodic images of the oxygens within the cutoff, nearest first
    distance = np.linalg.norm(
        oxygens[:, None] + translations - oxygens[molecule], axis=-1
    )
    which, image = np.nonzero(distance <= cutoff)
    nearest_first = np.argsort(distance[which, image])
    which, image = which[nearest_first], image[nearest_first]

    # the atoms (O, D, D) of these molecules, moved to their periodic image
    atom_index = (3 * which[:, None] + np.arange(3)).ravel()
    symbols = np.array(atoms.get_chemical_symbols())[atom_index]
    positions = atoms.positions[atom_index] + np.repeat(translations[image], 3, axis=0)
    auxmol = gto.M(atom=list(zip(symbols, positions.tolist())), basis=model.aux_basis)

    # each atom takes the coefficients predicted for it in the cell
    first, last = rho.auxmol.aoslice_by_atom()[:, 2:].T
    coeffs = np.concatenate([rho.coeffs[first[a] : last[a]] for a in atom_index])
    return RIDensity(auxmol, coeffs, nuclei=False)


def principal_coupling(rho, site, symbol):
    """Largest principal value (MHz, by magnitude) and asymmetry of the coupling at
    ``site``. Unlike the couplings above, these do not depend on the frame."""
    values = np.linalg.eigvalsh(Q[symbol] * CHI_AU * efg(rho, site))
    xx, yy, zz = values[np.argsort(np.abs(values))]
    return zz, (xx - yy) / zz


# %%
# We compute the couplings of every nucleus in the cell with :math:`R_c = 8` Å, which
# converges them within 0.3%, and those of each molecule of the cell alone, with the
# same geometry but without its neighbours.

mol = build_mole(gas.get_chemical_symbols(), gas.positions, basis="def2-svp")
rho_gas = model.predict(mol).rho

rows = []  # (phase, nucleus, chi, eta)
for site, symbol in enumerate("OHH"):
    rows.append(("gas", ISOTOPE[symbol], *principal_coupling(rho_gas, site, symbol)))

for molecule in range(len(ice) // 3):
    # the molecule in the crystal, with its neighbours
    crystal = molecules_around(rho_ice, ice, molecule, cutoff=8.0)
    # the same molecule, with the same geometry, on its own
    positions = ice.positions[3 * molecule : 3 * molecule + 3]
    alone = model.predict(build_mole(["O", "H", "H"], positions, basis="def2-svp")).rho
    for site, symbol in enumerate("OHH"):
        nucleus = ISOTOPE[symbol]
        rows.append(("ice monomer", nucleus, *principal_coupling(alone, site, symbol)))
        rows.append(("ice", nucleus, *principal_coupling(crystal, site, symbol)))

# average over the sites; the sign of chi(17O) changes between sites, since eta ~ 1
ice_table = pd.DataFrame(rows, columns=["phase", "nucleus", "chi", "eta"])
ice_table["chi"] = ice_table.chi.abs()
summary = ice_table.groupby(["nucleus", "phase"], sort=False).agg(
    chi=("chi", "mean"), spread=("chi", "std"), eta=("eta", "mean")
)
summary = summary.sort_index(level=0, sort_remaining=False)
experiment = {  # |chi| (MHz) and eta
    ("¹⁷O", "gas"): (10.107, 0.76),
    ("¹⁷O", "ice"): (6.525, 0.925),
    ("²H", "gas"): (0.3079, 0.135),
    ("²H", "ice"): (0.2148, 0.100),
}
summary[["exp. chi", "exp. eta"]] = [
    experiment.get(i, (np.nan, np.nan)) for i in summary.index
]
print(summary.round(3))

# %%
# The experimental :math:`^{2}\mathrm{H}` coupling in ice is the mean of the two values
# measured for the deuterons along and off the hexagonal axis. Below, each model value
# is shown relative to the gas-phase one, with the spread over the sites of the cell.

fig, axes = plt.subplots(1, 2, figsize=(7, 3), dpi=200, constrained_layout=True)
for ax, nucleus in zip(axes, ["²H", "¹⁷O"]):
    data = summary.loc[nucleus]
    x = np.arange(len(data))
    model_ratio = data.chi / data.chi["gas"]
    model_spread = data.spread / data.chi["gas"]
    exp_ratio = data["exp. chi"] / data["exp. chi"]["gas"]
    ax.errorbar(x, model_ratio, yerr=model_spread, marker="x", ls="", label="PET-ρ")
    ax.plot(
        x, exp_ratio, marker="s", ls="", mfc="none", color="0.3", label="experiment"
    )
    ax.set_xticks(x, data.index)
    ax.set_title(nucleus)
    ax.set_ylim(0.55, 1.1)
axes[0].set_ylabel(r"$|\chi| / |\chi_\mathrm{gas}|$")
axes[0].legend(frameon=False)
plt.show()

# %%
# The model reproduces the change from gas to ice. For :math:`^{2}\mathrm{H}`, the
# coupling drops by 26%, from 324 to 240 kHz, against 30% in experiment, and the
# asymmetry drops from 0.125 to 0.089, against 0.135 to 0.100. The ice monomers show
# where the drop comes from: about half of it is already there without the
# neighbours, because the O--D bond is longer in ice (0.984 Å, against 0.962 Å in the
# gas), and the other half comes from the density and nuclei of the neighbours, at the
# end of the hydrogen bond. Both values are 5% to 12% above experiment, as for the
# gas-phase molecules above, and the error lies in DFT on these static structures.
# On clusters of two shells of molecules around three of those in the cell, DFT gives
# 246 kHz and the RI fit 240 kHz, and the model matches the fit within 0.3%. DFT also
# predicts the same 26% drop from the gas.
#
# For :math:`^{17}\mathrm{O}`, the couplings are about 25% below experiment in both
# phases, for the reason discussed for pyridine. Their ratio, 0.65, and the asymmetry
# in ice, 0.92, match the experiment, but the first agreement is partly fortuitous:
# the fit keeps 73% of the DFT coupling in the gas and 70% in the clusters, so the
# ratio of the model is 6% below that of DFT, 0.69.
#
# Outlook: other solids
# ---------------------
#
# Molecular crystals are the simple case. For ionic or covalent solids, where the
# crystal cannot be split into neutral pieces, a model can be trained on all-electron
# periodic densities, for example from `FHI-aims <https://fhi-aims.org>`_, whose
# auxiliary basis is built from products of its numeric atomic orbitals and so
# contains the tight core shapes. Learning on such a basis gives
#
# .. math::
#
#    \rho(\mathbf{r}) = \sum_{\mathbf{L}} \sum_i \sum_k c^i_k \, \chi^i_k(\mathbf{r} -
#    \mathbf{R}_i - \mathbf{L}) \;,
#
# summed over lattice vectors :math:`\mathbf{L}`. The lattice sums of the potential
# converge only conditionally, so the EFG is split Ewald-style,
#
# .. math::
#
#    V_{\alpha\beta}(\mathbf{R}_I) = V^{\mathrm{SR}}_{\alpha\beta}(\mathbf{R}_I)
#    - \frac{4\pi}{\Omega} \sum_{\mathbf{G} \neq 0} \frac{G_\alpha G_\beta}{G^2} \,
#    e^{-G^2/4\beta^2} \, \tilde{n}(\mathbf{G}) \, e^{i \mathbf{G} \cdot \mathbf{R}_I}
#    \;,
#
# with :math:`\tilde{n}` the Fourier transform of the total (nuclear minus electronic)
# charge in a cell of volume :math:`\Omega`. :math:`V^{\mathrm{SR}}` is the sum of this
# recipe with :math:`1/r` replaced by :math:`\mathrm{erfc}(\beta r)/r`, over the atoms
# near :math:`I`. The Gaussian factor cuts off large :math:`\mathbf{G}`, so the
# near-nucleus density, which dominates the EFG, enters the reciprocal-space sum only
# through its low multipole moments, and otherwise enters the real-space term. There,
# the argument of the previous section holds for the screened kernel too: among the
# functions on nucleus :math:`I`, only those with :math:`l = 2` contribute, with the
# :math:`1/r^3` weight cut off beyond :math:`r \sim 1/\beta`. This is a radial integral
# that an all-electron code can evaluate on its atomic grids. For heavier nuclei, the
# reference densities should be (at least scalar-) relativistic.
