"""Material-node layout and signed Jacobians for moving quadrature meshes."""

import basix
import numpy as np
from mpi4py import MPI


class MovingGrid:
    """Track material coordinates and reject invalid trial geometries.

    Map geometry nodes to local field indices, including ghosts. Test
    orientation relative to the initial cell at the quadrature points
    and corners of tensor-product cells. Affine simplices need one test.
    """

    def _setup_geometry(self):
        mesh = self.sim.msh
        self.x0 = mesh.geometry.x.copy()
        self.geometry_to_v = np.full(len(self.x0), -1, dtype=np.int32)
        self.geometry_to_v[mesh.geometry.dofmap] = self.V.dofmap.list
        if np.any(self.geometry_to_v < 0) or not np.allclose(
            self.V.tabulate_dof_coordinates()[self.geometry_to_v], self.x0
        ):
            raise RuntimeError("Incompatible geometry interpolation map")
        self.geo_cells = mesh.geometry.dofmap[: mesh.topology.index_map(self.dim).size_local]
        ref = mesh.basix_cell()
        coord = basix.create_element(
            basix.ElementFamily.P, ref, 1, basix.LagrangeVariant.equispaced
        )
        if coord.dim != self.geo_cells.shape[1]:
            raise ValueError("Moving quadrature meshes need first-order geometry")
        # Affine triangles and tetrahedra have one constant Jacobian. A bilinear or
        # trilinear map needs the corner and quadrature-point checks.
        pts = (
            basix.geometry(ref)[:1]
            if ref in (basix.CellType.triangle, basix.CellType.tetrahedron)
            else np.vstack((self.quad_points, basix.geometry(ref)))
        )
        self._G = (
            coord.tabulate(1, pts)[1 : 1 + self.dim, :, :, 0]
            .transpose(1, 0, 2)
            .reshape(-1, coord.dim)
            .copy()
        )
        self.det0 = self._jac(self.x0)
        valid = np.isfinite(self.det0).all() and np.all(
            (self.det0 > 0.0).all(axis=1) | (self.det0 < 0.0).all(axis=1)
        )
        if not mesh.comm.allreduce(bool(valid), op=MPI.LAND):
            raise ValueError("Degenerate initial mesh")
        self.jmin = self.jmax = 1.0
        if self.dim == 3:
            self.geometry_to_u = np.full(len(self.x0), -1, dtype=np.int32)
            self.geometry_to_u[mesh.geometry.dofmap] = self.W.dofmap.list
            if np.any(self.geometry_to_u < 0) or not np.allclose(
                self.W.tabulate_dof_coordinates()[self.geometry_to_u], self.x0
            ):
                raise RuntimeError("Incompatible displacement and geometry maps")
            self._dg = self.DG0.dofmap.list[: len(self.geo_cells), 0]
            self.last_weights = self.weights = self._weights(self.det0)

    def _jac(self, xyz):
        cells = xyz[self.geo_cells, : self.dim]
        J = (self._G @ cells).reshape(len(cells), len(self._G) // self.dim, self.dim, self.dim)
        if self.dim == 2:
            return J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
        a, b, c = J[:, :, 0], J[:, :, 1], J[:, :, 2]
        return (
            a[:, :, 0] * (b[:, :, 1] * c[:, :, 2] - b[:, :, 2] * c[:, :, 1])
            - a[:, :, 1] * (b[:, :, 0] * c[:, :, 2] - b[:, :, 2] * c[:, :, 0])
            + a[:, :, 2] * (b[:, :, 0] * c[:, :, 1] - b[:, :, 1] * c[:, :, 0])
        )

    def _weights(self, det):
        # The single determinant of each affine tetrahedron broadcasts over
        # all its quadrature points. For hexes exclude the extra corner checks.
        return abs(det[:, : len(self.quad_weights)]) * self.quad_weights

    def valid_mesh(self, x):
        det = self._jac(x)
        valid = np.isfinite(x).all() and np.isfinite(det).all() and (det * self.det0 > 0.0).all()
        return self.sim.msh.comm.allreduce(bool(valid), op=MPI.LAND)

    def _candidate(self, origin):
        mesh = self.sim.msh
        scale = float(self.sim.params.ucstar_float)
        if self.total and origin is None and self.dim == 3:
            x = self.x0 + scale * self.w.x.array.reshape(-1, 3)[self.geometry_to_u]
        else:
            x = (mesh.geometry.x if origin is None else origin).copy()
            du = self._mesh_displacement
            du.interpolate(self._mesh_displacement_expr)
            du.x.scatter_forward()
            x[:, : self.dim] += scale * du.x.array.reshape(-1, self.dim)[self.geometry_to_v]
        det = self._jac(x)
        ratio = det / self.det0
        valid = np.isfinite(x).all() and np.isfinite(ratio).all() and (ratio > 0.0).all()
        if not mesh.comm.allreduce(bool(valid), op=MPI.LAND):
            raise FloatingPointError("Inverted or nonfinite updated mesh")
        return x, det

    def _jacobian_bounds(self, det):
        mesh = self.sim.msh
        rel = det / self.det0
        self.jmin = mesh.comm.allreduce(rel.min(initial=np.inf), op=MPI.MIN)
        self.jmax = mesh.comm.allreduce(rel.max(initial=-np.inf), op=MPI.MAX)

    def _accept_geometry(self, x, det):
        mesh = self.sim.msh
        self._jacobian_bounds(det)
        mesh.geometry.x[:] = x
        if self.dim == 3:
            self.last_weights, self.weights = self.weights, self._weights(det)
            self.area_ratio.x.array[self._dg] = self.weights.sum(1) / self._weights(self.det0).sum(
                1
            )
            self.area_ratio.x.scatter_forward()
        else:
            self._update_cell_areas()
