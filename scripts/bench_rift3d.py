"""Compare single fresh displacement corrections from a saved 3D rift.

Run once per solver in a fresh process. The input flags are those of rift3d.py.
Requires one MPI rank and a saved step before the final imposed opening.
"""

import json
import resource
from time import perf_counter

import numpy as np
from rift3d import Output, build, comm, options


def main():
    a = options()
    if comm.size != 1 or not a.restart_from or a.out.resolve() == a.restart_from.parent.resolve():
        raise ValueError("Use one rank, a snapshot, and a new output directory")
    if a.out.exists():
        raise FileExistsError(a.out)
    sim, op, scale = build(a)
    out = Output(sim, a, scale)
    first = out.restore()
    op(a.loads[first])
    m = sim.momentum
    t0 = perf_counter()
    m.solve()
    elapsed = perf_counter() - t0
    residual = m.b.duplicate()
    m.A.mult(m.correction.x.petsc_vec, residual)
    residual.axpy(-1.0, m.b)
    # Canonical coordinate order, independent of the partitioner.
    _, ids = out.maps[1]
    corr = np.empty((len(ids), 3))
    corr[ids] = m.correction.x.array.reshape(-1, 3) * scale
    record = {
        "solver": a.solver,
        "ndof": m.A.size[0],
        "opening_mm": a.loads[first],
        "seconds": elapsed,
        "peak_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "linear_relative_residual": residual.norm() / m.b.norm(),
        "iterations": m.nlinear,
    }
    print(json.dumps(record))
    (a.out / "benchmark.json").write_text(json.dumps(record, indent=2) + "\n")
    np.save(a.out / "correction_mm.npy", corr)
    residual.destroy()


if __name__ == "__main__":
    main()
