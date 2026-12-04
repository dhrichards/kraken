#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stddef.h>
#include <stdint.h>

/* Principal strains are in ascending order. These are exactly the four
   branch tests in Kraken's no-tension stress. */
static int branch(const double elastic[3], double nu) {
    if (elastic[0] > 0)
        return 0;
    if (elastic[1] + nu * elastic[0] > 0)
        return 1;
    if ((1 - nu) * elastic[2] + nu * (elastic[0] + elastic[1]) > 0)
        return 2;
    return 3;
}

/* Each intermediate branch is an isotropic stiffness plus a rank-one
   correction. The deviatoric flow preserves mean strain. */
static void principal(const double trial[3], double elastic[3], int branch_index,
                      double creep_time, double degradation, double nu) {
    double isotropic_factor = branch_index < 2 ? degradation : 1.0,
           relaxation = 1. / (1. + 2. * creep_time * isotropic_factor);
    double mean = (trial[0] + trial[1] + trial[2]) / 3.;
    for (int j = 0; j < 3; j++)
        elastic[j] = mean + relaxation * (trial[j] - mean);
    if (branch_index == 0 || branch_index == 3)
        return;
    double v[3], coefficient;
    if (branch_index == 1) {
        v[0] = 1.;
        v[1] = v[2] = 0.;
        coefficient = (1. - degradation) * 2. * (1. + nu);
    } else {
        v[0] = v[1] = nu;
        v[2] = 1. - nu;
        coefficient = -(1. - degradation) * 2. * (1. + nu) / ((1. - 2. * nu) * (1. - nu * nu));
    }
    double direction_mean = (v[0] + v[1] + v[2]) / 3.;
    double dot = 0., norm = 0.;
    for (int j = 0; j < 3; j++) {
        dot += v[j] * elastic[j];
        norm += (v[j] - direction_mean) * (v[j] - direction_mean);
    }
    double factor = creep_time * relaxation * coefficient * dot /
                    (1. + creep_time * relaxation * coefficient * norm);
    for (int j = 0; j < 3; j++)
        elastic[j] -= factor * (v[j] - direction_mean);
}

static void stress_branch(const double elastic[3], int branch_index, double degradation,
                          double nu, double stress[3]) {
    double isotropic_factor = branch_index < 2 ? degradation : 1.,
           trace = elastic[0] + elastic[1] + elastic[2], lam = 2. * nu / (1. - 2. * nu);
    for (int j = 0; j < 3; j++)
        stress[j] = isotropic_factor * (lam * trace + 2. * elastic[j]);
    if (branch_index == 1)
        stress[0] += (1. - degradation) * 2. * (1. + nu) * elastic[0];
    if (branch_index == 2) {
        double coefficient = -(1. - degradation) * 2. * (1. + nu) /
                             ((1. - 2. * nu) * (1. - nu * nu)) *
                             (nu * (elastic[0] + elastic[1]) + (1. - nu) * elastic[2]);
        stress[0] += nu * coefficient;
        stress[1] += nu * coefficient;
        stress[2] += (1. - nu) * coefficient;
    }
}
static int response(const double trial[3], double creep_time, double degradation, double nu,
                    int *branch_index, double elastic[3], double stress[3]) {
    *branch_index = branch(trial, nu);
    for (int j = -1; j < 4; j++) {
        if (j >= 0)
            *branch_index = j;
        principal(trial, elastic, *branch_index, creep_time, degradation, nu);
        if (branch(elastic, nu) == *branch_index)
            break;
    }
    if (branch(elastic, nu) != *branch_index)
        return 1;
    stress_branch(elastic, *branch_index, degradation, nu, stress);
    return 0;
}
static void map_tensor(const double stress[3], int low_index, int high_index, double axis_diff,
                       double axis_shear, double res[3]) {
    double sm = .5 * (stress[high_index] + stress[low_index]),
           sd = .5 * (stress[high_index] - stress[low_index]);
    res[0] = sm + sd * axis_diff;
    res[1] = sm - sd * axis_diff;
    res[2] = sd * axis_shear;
}
/* Return stress and the consistent in-plane tangent for strains (xx,zz,2*xz).
   A scalar solve also covers fully implicit cubic Glen creep. */
static int material(const double *in, double *out, double dt, double nu, double theta,
                    char *failure, size_t failure_size) {
    double xx = in[0], yy = in[1], zz = in[2], shear = in[3], degradation = in[4],
           shift = in[5], frozen_time = dt * (1. - theta) * in[6];
    double mean = .5 * (xx + zz), diff = .5 * (xx - zz), radius = hypot(diff, shear);
    double low = mean - radius + shift, high = mean + radius + shift, mid = yy + shift;
    double trial[3], elastic[3], stress[3], deviator[3], tangent_deviator[3];
    int low_index, high_index;
    if (mid < low) {
        trial[0] = mid;
        trial[1] = low;
        trial[2] = high;
        low_index = 1;
        high_index = 2;
    } else if (mid > high) {
        trial[0] = low;
        trial[1] = high;
        trial[2] = mid;
        low_index = 0;
        high_index = 1;
    } else {
        trial[0] = low;
        trial[1] = mid;
        trial[2] = high;
        low_index = 0;
        high_index = 2;
    }
    double creep_time = frozen_time, tangent_invariant = 0., stress_invariant = 0.;
    int branch_index = 0, final_evaluation = 0;
    const int max_iterations = 80;
    const double creep_tolerance = 1.e-7;
    /* In implicit cubic creep, solve for a = dt*[ (1-theta)*f0 + theta*|S|^2/2 ].
       Differentiating this scalar root supplies the rank-one tangent correction. */
    for (int iteration = 0; ; iteration++) {
        if (response(trial, creep_time, degradation, nu, &branch_index, elastic, stress)) {
            snprintf(failure, failure_size, "no consistent no-tension branch");
            return 1;
        }
        double sm = (stress[0] + stress[1] + stress[2]) / 3.;
        stress_invariant = 0.;
        for (int j = 0; j < 3; j++) {
            deviator[j] = stress[j] - sm;
            stress_invariant += .5 * deviator[j] * deviator[j];
        }
        if (theta == 0.)
            break;
        double delta_elastic[3];
        principal(deviator, delta_elastic, branch_index, creep_time, degradation, nu);
        stress_branch(delta_elastic, branch_index, degradation, nu, tangent_deviator);
        tangent_invariant = 0.;
        for (int j = 0; j < 3; j++)
            tangent_invariant += deviator[j] * tangent_deviator[j];
        /* Use the corrected creep time for both the stress and its tangent. */
        if (final_evaluation)
            break;
        double delta = (frozen_time + dt * theta * stress_invariant - creep_time) /
                       (1. + dt * theta * tangent_invariant);
        double tolerance = creep_tolerance * (1. + creep_time);
        if (!isfinite(delta) || !isfinite(creep_time + delta)) {
            snprintf(failure, failure_size, "non-finite implicit Glen creep update at iteration %d",
                     iteration + 1);
            return 1;
        }
        if (delta == 0.)
            break;
        final_evaluation = fabs(delta) < tolerance;
        if (!final_evaluation && iteration + 1 == max_iterations) {
            snprintf(failure, failure_size,
                     "implicit Glen creep reached %d iterations (|correction|=%.6e, tolerance=%.6e)",
                     max_iterations, fabs(delta), tolerance);
            return 1;
        }
        creep_time = fmax(frozen_time, creep_time + delta);
    }
    double axis_diff = radius > 1.e-14 ? diff / radius : 1.,
           axis_shear = radius > 1.e-14 ? shear / radius : 0.;
    double q[3];
    for (int j = 0; j < 3; j++)
        q[j] = trial[j] - elastic[j];
    map_tensor(q, low_index, high_index, axis_diff, axis_shear, out);
    map_tensor(stress, low_index, high_index, axis_diff, axis_shear, out + 3);
    double pressure = (2. + 6. * nu / (1. - 2. * nu)) * shift;
    out[3] -= pressure;
    out[4] -= pressure;
    for (int column = 0; column < 3; column++) {
        double dm = column < 2 ? .5 : 0.,
               dd = column == 0 ? .5 : (column == 1 ? -.5 : 0.),
               ds = column == 2 ? .5 : 0.;
        double dr = axis_diff * dd + axis_shear * ds, delta_trial[3] = {0., 0., 0.},
               delta_elastic[3], delta_stress[3];
        delta_trial[low_index] = dm - dr;
        delta_trial[high_index] = dm + dr;
        principal(delta_trial, delta_elastic, branch_index, creep_time, degradation, nu);
        stress_branch(delta_elastic, branch_index, degradation, nu, delta_stress);
        if (theta != 0.) {
            double qd = 0.;
            for (int j = 0; j < 3; j++)
                qd += tangent_deviator[j] * delta_trial[j];
            qd *= dt * theta / (1. + dt * theta * tangent_invariant);
            for (int j = 0; j < 3; j++)
                delta_stress[j] -= tangent_deviator[j] * qd;
        }
        double value[3];
        map_tensor(delta_stress, low_index, high_index, axis_diff, axis_shear, value);
        double tangent;
        if (radius > 1.e-12)
            tangent = (stress[high_index] - stress[low_index]) / (2. * radius);
        else {
            double side[3] = {0., 0., 0.}, dy2[3], dside[3];
            side[high_index] = 1.;
            side[low_index] = -1.;
            principal(side, dy2, branch_index, creep_time, degradation, nu);
            stress_branch(dy2, branch_index, degradation, nu, dside);
            tangent = .5 * (dside[high_index] - dside[low_index]);
        }
        value[0] += tangent * (dd - axis_diff * dr);
        value[1] -= tangent * (dd - axis_diff * dr);
        value[2] += tangent * (ds - axis_shear * dr);
        for (int j = 0; j < 3; j++)
            out[6 + 3 * j + column] = value[j];
    }
    for (int j = 0; j < 15; j++) {
        if (!isfinite(out[j])) {
            snprintf(failure, failure_size, "non-finite %s",
                     j < 3 ? "viscous strain increment" : (j < 6 ? "stress" : "tangent"));
            return 1;
        }
    }
    return 0;
}

/* Each input row holds trial xx, yy, zz, xz, degradation, pressure shift and
   lagged fluidity. Output rows hold three viscous increments, three stresses
   and the 3x3 tangent with respect to (xx, zz, 2*xz). Use the buffer protocol
   so building the extension only requires the Python development headers. */
static int is_double_matrix(const Py_buffer *v, Py_ssize_t columns) {
    return v->ndim == 2 && v->shape[1] == columns && v->itemsize == sizeof(double)
           && strcmp(v->format, "d") == 0 && (uintptr_t)v->buf % sizeof(double) == 0;
}

static PyObject *run_update(PyObject *args, int report_failure) {
    Py_buffer trial, result;
    double dt, nu, theta;
    PyObject *input, *output;
    if (!PyArg_ParseTuple(args, "OOddd:update", &input, &output, &dt, &nu, &theta))
        return NULL;
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (PyObject_GetBuffer(input, &trial, flags) < 0)
        return NULL;
    if (PyObject_GetBuffer(output, &result, flags | PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&trial);
        return NULL;
    }

    PyObject *status = NULL;
    if (!is_double_matrix(&trial, 7) || !is_double_matrix(&result, 15)
            || trial.shape[0] != result.shape[0]) {
        PyErr_SetString(PyExc_ValueError,
                        "Expected contiguous float64 input (n,7) and writable output (n,15)");
    } else {
        const double *src = trial.buf;
        double *dst = result.buf;
        Py_ssize_t failed_row = -1;
        char failure[192];
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t i = 0; i < trial.shape[0]; ++i) {
            if (material(src + 7*i, dst + 15*i, dt, nu, theta, failure, sizeof(failure))) {
                failed_row = i;
                break;
            }
        }
        Py_END_ALLOW_THREADS
        if (failed_row >= 0 && report_failure)
            PyErr_Format(PyExc_RuntimeError, "local quadrature point %zd: %s", failed_row, failure);
        else
            status = PyBool_FromLong(failed_row < 0);
    }
    PyBuffer_Release(&result);
    PyBuffer_Release(&trial);
    return status;
}

static PyObject *update(PyObject *module, PyObject *args) {
    return run_update(args, 0);
}

static PyObject *update_checked(PyObject *module, PyObject *args) {
    return run_update(args, 1);
}

static PyMethodDef methods[] = {
    {"update", update, METH_VARARGS, "Fill no-tension material increments, stresses and tangents."},
    {"update_checked", update_checked, METH_VARARGS, "As update, raising with the failing quadrature point and reason."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_multirate_material", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__multirate_material(void) {
    return PyModule_Create(&definition);
}
