"""Kinematics, pressure loads and ice flow laws in model units."""

import ufl
from .invariants import eigenstate
from dolfinx import fem, default_scalar_type
import numpy as np

def viscous_strain(q):
    """Unpack a viscous strain increment into a symmetric 3 × 3 tensor.

    The plane vector contains xx, zz and tensor xz. Zero trace gives yy.
    The volume vector contains xx, yy, zz, 2yz, 2xz and 2xy.
    """
    if ufl.shape(q) == (6,):
        return ufl.as_tensor([
            [q[0], q[5]/2, q[4]/2],
            [q[5]/2, q[1], q[3]/2],
            [q[4]/2, q[3]/2, q[2]],
        ])
    return ufl.as_tensor([
        [q[0], 0,             q[2]],
        [0,   -q[0] - q[1],   0],
        [q[2], 0,             q[1]],
    ])

def L(du):
    """Return the 3D displacement gradient, embedding a 2D section in the x–z plane."""
    if du.ufl_shape == (3,):
        return ufl.grad(du)
    # Mesh coordinates: (x, z)
    # Tensor coordinates: (x, y, z)
    return ufl.as_tensor([
        [du[0].dx(0), 0, du[0].dx(1)],
        [0,             0, 0],
        [du[1].dx(0), 0, du[1].dx(1)],
    ])


def tr_e(A):
    """Compute the trace for the supplied representation.

    The reduced 2 × 2 convention assumes the missing transverse component
    equals half the in-plane trace. For 3 × 3 material tensors the ordinary
    trace includes the stored transverse component.
    """
    if ufl.shape(A)[0] == 2:
        return 1.5*ufl.tr(A)
    else:
        return ufl.tr(A)

def viscosity(ε, n, eps=1.e-11, A=1.0): 
    """Effective viscosity for Glen flow from a regularised strain-rate invariant."""
    εe2 = ufl.inner(ε, ε) / 2 + eps
    return  0.5*A**(-1/n) * εe2**((1 - n) / (2 * n))

def viscosity_stress(σD,n,eps=1e-11,A=1.0):
    """Effective viscosity from the deviatoric stress invariant."""
    σDe2 = ufl.inner(σD,σD)/2 + eps
    return (0.5/A)*σDe2**((1 - n) / 2)

def viscous_energy(ε, n, eps = 1e-12, A=1.0):
    η = viscosity(ε, n, eps, A)
    return (2*n/(n+1))*η*ufl.inner(ε, ε) 


def ε(u):
    return ufl.sym(ufl.grad(u))

def largest_eigenvalue(A):
    λ, M = eigenstate(A)
    return λ[-1]

def positive_part(x):
    return ufl.max_value(0.0,x)


def negative_part(x):
    return 0.5*(x-abs(x))


def water_pressure(msh,v,ρw,ucstar=1.0, level = 0.0):
    """Evaluate exterior hydrostatic pressure at the displaced vertical coordinate."""
    x = ufl.SpatialCoordinate(msh)
    z = x[msh.geometry.dim-1] + ucstar*v[msh.geometry.dim-1]
    z = z - level
    return ufl.max_value(0.0,-ρw*z) 

def water_pressure_static(msh,ρw,level=0.0):
    """Evaluate hydrostatic pressure at the current mesh elevation."""
    x = ufl.SpatialCoordinate(msh)
    z = x[msh.geometry.dim-1]
    z = z - level
    return ufl.max_value(0.0,-ρw*z) 

def modified_water_pressure(msh,ρw,ρm,sealevel=0.0,cracklevel=0.0):
    x = ufl.SpatialCoordinate(msh)
    z = x[msh.geometry.dim-1]
    pw = ufl.max_value(0.0,-ρw*(z-sealevel))
    pc = ufl.max_value(0.0,-ρw*(z-cracklevel))


    def smoothstep(x, x_c, width):
        return 0.5*(1 + ufl.tanh((x-x_c)/width))

    def smoothtransition(a, b, x, x_c, width):
        return a + (b-a)*smoothstep(x, x_c, width)
    # return ufl.max_value(pw,pc)
    return smoothtransition(pw,pc, z, 0.7, 0.05)




def body_force(msh):
    """Return a constant downward unit vector in the mesh dimension."""
    if msh.geometry.dim == 2:
        f = fem.Constant(msh, default_scalar_type((0.0, -1.0)))
    else:
        f = fem.Constant(msh, default_scalar_type((0.0, 0.0,-1.0)))
    return f


def rate_factor(T):
    """Evaluate the cubic Glen rate factor in Pa⁻³ s⁻¹ for a UFL temperature in °C."""
    # https://elmerice.elmerfem.org/wiki/doku.php?id=problems:rheology
    R = 8.314
    Q = ufl.conditional(ufl.gt(T,-10),115e3,60e3)
    A0 = ufl.conditional(ufl.gt(T,-10),2.42736e-02,2.89165e-13)
    # Q = 60e3
    # A0 = 2.89165e-13
    return A0*ufl.exp(-Q/(R*(T+273.15)))

def rate_factor_np(T):
    """Evaluate the cubic Glen rate factor in Pa⁻³ s⁻¹ for NumPy temperatures in °C."""
    # https://elmerice.elmerfem.org/wiki/doku.php?id=problems:rheology
    R = 8.314
    Q = np.where(T>-10,115e3,60e3)
    A0 = np.where(T>-10,2.42736e-02,2.89165e-13)
    # Q = 60e3
    # A0 = 2.89165e-13
    return A0*np.exp(-Q/(R*(T+273.15)))


def corotational_increment(du, ucstar):
    """Return the polar rotation and logarithmic stretch of an in-plane increment.

    The pair `(R3, de3)` is embedded in x, y, z order, with y transverse.
    The stretch uses the scaling of `sym(L(du))`. A positive deformation
    determinant and positive `ucstar` are required. The moving quadrature
    solver uses the separate first-order Jaumann update.
    """
    L3 = L(du)

    L2 = ufl.as_matrix((
        (L3[0, 0], L3[0, 2]),
        (L3[2, 0], L3[2, 2]),
    ))

    I2 = ufl.Identity(2)
    f2 = I2 + ucstar * L2

    # Proper polar rotation: f2 = V2 * R2.
    c = f2[0, 0] + f2[1, 1]
    s = f2[1, 0] - f2[0, 1]
    norm = ufl.sqrt(c*c + s*s)

    R2 = ufl.as_matrix((
        (c, -s),
        (s,  c),
    )) / norm

    V2 = ufl.sym(ufl.dot(f2, R2.T))

    # Matrix logarithm of the symmetric positive-definite V2.
    m = 0.5 * ufl.tr(V2)
    B = V2 - m * I2

    # V2 has eigenvalues m * (1 +/- t).
    t2 = 0.5 * ufl.inner(B, B) / (m*m)

    # Safe evaluation at repeated eigenvalues.
    t = ufl.sqrt(ufl.max_value(t2, 1.0e-16))

    ratio = ufl.conditional(
        ufl.lt(t2, 1.0e-8),
        1.0 + t2 / 3.0 + t2*t2 / 5.0,
        0.5 * ufl.ln((1.0 + t) / (1.0 - t)) / t,
    )

    logV2 = (
        0.5 * ufl.ln(ufl.det(V2)) * I2
        + (ratio / m) * B
    )

    de2 = logV2 / ucstar

    R3 = ufl.as_matrix((
        (R2[0, 0], 0.0, R2[0, 1]),
        (0.0,      1.0, 0.0),
        (R2[1, 0], 0.0, R2[1, 1]),
    ))

    de3 = ufl.as_matrix((
        (de2[0, 0], 0.0, de2[0, 1]),
        (0.0,       0.0, 0.0),
        (de2[1, 0], 0.0, de2[1, 1]),
    ))

    return R3, de3

