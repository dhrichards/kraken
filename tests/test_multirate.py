import unittest
from unittest.mock import patch

import numpy as np
from dolfinx import mesh
from mpi4py import MPI

from kraken.base import Simulation
from kraken.damage.higherorder import AT1Bounded
from kraken.momentum.tensorquadrature_multirate import TensorMultirate


class TestMultirate(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation(mesh.create_unit_square(MPI.COMM_WORLD, 2, 2))
        self.sim.setup(TensorMultirate, AT1Bounded)
        self.sim.params.dt.value = 2. * self.sim.params.τ_float
        self.sim.enable_multirate()

    def test_growth_from_driver_timestep(self):
        sim = self.sim
        sim.params.dt.value = 0.01 * sim.params.τ_float
        sim.enable_multirate()
        with patch.object(sim, "fixed_point", side_effect=[(1, 12), (1, 3), (1, 2)]):
            sizes = [sim.advance_multirate().dtstar for _ in range(3)]
        np.testing.assert_allclose(sizes, [0.01, 0.01, 0.02])

    def test_cap_applies_to_first_and_later_steps(self):
        sim = self.sim
        sim.params.dt.value = 20. * sim.params.τ_float
        sim.enable_multirate(max_dtstar=0.5)
        with patch.object(sim, "fixed_point", return_value=(1, 2)):
            self.assertEqual([sim.advance_multirate().dtstar for _ in range(3)], [0.5] * 3)

    def test_mesh_predictor_uses_endpoint_for_small_variable_steps(self):
        sim = self.sim
        sim.params.dt.value = 0.25 * sim.params.τ_float
        sim.enable_multirate(max_dtstar=0.375)
        with patch.object(sim, "fixed_point", return_value=(1, 2)):
            self.assertEqual(sim.advance_multirate().dtstar, 0.25)
        # Impose constant mesh velocity since the saved previous level.
        sim.msh.geometry.x[:, 1] += 0.125
        start = sim.msh.geometry.x.copy()

        def check_prediction(*, implicit_creep):
            self.assertTrue(implicit_creep)
            np.testing.assert_allclose(sim.msh.geometry.x[:, 1], start[:, 1] + 1.5 * 0.125)
            return 1, 2

        with patch.object(sim, "fixed_point", side_effect=check_prediction):
            self.assertEqual(sim.advance_multirate().dtstar, 0.375)

    def test_growth_iteration_threshold(self):
        for options, expected in (({}, 4.), ({"growth_iterations": 2}, 2.)):
            with self.subTest(options=options):
                self.sim.params.dt.value = 2. * self.sim.params.τ_float
                self.sim.enable_multirate(**options)
                with patch.object(self.sim, "fixed_point", side_effect=[(1, 4), (1, 3), (1, 2)]):
                    sizes = [self.sim.advance_multirate().dtstar for _ in range(3)]
                self.assertEqual(sizes, [2., 2., expected])

    def test_slow_convergence_keeps_step_and_live_iteration_limit(self):
        sim = self.sim
        with patch.object(sim, "fixed_point", return_value=(1, 2)):
            self.assertEqual(sim.advance_multirate().dtstar, 2.)
        sim.max_its = 35

        def slow_solve(*, implicit_creep):
            self.assertTrue(implicit_creep)
            self.assertEqual(sim.max_its, 35)
            return 1, 19

        with patch.object(sim, "fixed_point", side_effect=slow_solve):
            for _ in range(2):
                step = sim.advance_multirate()
                self.assertEqual((step.dtstar, step.iterations, step.attempts), (4., 19, 1))

    def test_retry_keeps_bdf2_history_and_holds(self):
        sim = self.sim
        with patch.object(sim, "fixed_point", return_value=(1, 2)):
            sim.advance_multirate()
        geometry = sim.msh.geometry.x.copy()
        damage = sim.damage.w_prev_time.x.array.copy()
        methods = []

        def solve(*, implicit_creep):
            np.testing.assert_array_equal(sim.msh.geometry.x, geometry)
            np.testing.assert_array_equal(sim.damage.w_prev_time.x.array, damage)
            methods.append(implicit_creep)
            if len(methods) <= 2:
                sim.msh.geometry.x[:, 1] += 0.25
                sim.damage.w_prev_time.x.array[:] = 0.5
                if len(methods) == 1:
                    return 2, sim.max_its
                raise RuntimeError("forced solve failure")
            return 1, 2

        with patch.object(sim, "fixed_point", side_effect=solve):
            step = sim.advance_multirate()
            self.assertEqual((step.dtstar, step.attempts, step.iterations), (0.16, 3, 2))
            self.assertEqual(methods, [True, True, True])
            self.assertEqual(sim.advance_multirate().dtstar, 0.16)
            self.assertEqual(sim.advance_multirate().dtstar, 0.32)

    def test_bottom_event_returns_at_the_converged_endpoint(self):
        with patch.object(self.sim, "fixed_point", side_effect=[(1, 2), (4, 12)]):
            self.sim.advance_multirate()
            step = self.sim.advance_multirate()
        self.assertEqual((step.flag, step.dtstar, step.iterations, step.attempts), (4, 4., 12, 1))

    def test_invalid_committed_mesh_restores_state_on_exhaustion(self):
        sim = self.sim
        sim.enable_multirate(max_retries=0)
        geometry = sim.msh.geometry.x.copy()
        damage = sim.damage.w_prev_time.x.array.copy()
        previous_dt = float(sim.params.dt.value)
        commit = sim._commit_timestep

        def invalid_commit(*, mesh_origin):
            sim.damage.w.x.array[sim.damage.d_to_W] = 0.4
            commit(mesh_origin=mesh_origin)
            if sim.msh.comm.rank == 0:
                sim.msh.geometry.x[:, 0] = 0.

        with patch.object(sim, "_commit_timestep", side_effect=invalid_commit), \
             patch.object(sim, "fixed_point", return_value=(1, 2)):
            with self.assertRaisesRegex(RuntimeError, "updated mesh"):
                sim.advance_multirate()
        np.testing.assert_array_equal(sim.msh.geometry.x, geometry)
        np.testing.assert_array_equal(sim.damage.w_prev_time.x.array, damage)
        self.assertEqual(float(sim.params.dt.value), previous_dt)
        with patch.object(sim, "fixed_point", return_value=(1, 2)):
            step = sim.advance_multirate()
            self.assertEqual((step.dtstar, step.attempts), (2., 1))
