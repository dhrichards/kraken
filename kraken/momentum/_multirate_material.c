#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stddef.h>
#include <stdint.h>

#include "_principal.h"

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
                    int tangent_required, char *failure, size_t failure_size) {
    double xx = in[0], yy = in[1], zz = in[2], shear = in[3], degradation = in[4],
           shift = in[5];
    double mean = .5 * (xx + zz), diff = .5 * (xx - zz), radius = hypot(diff, shear);
    double low = mean - radius + shift, high = mean + radius + shift, mid = yy + shift;
    double trial[3];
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
    KrakenReturn r;
    if (!creep_return(trial, dt, nu, degradation, theta, in[6], tangent_required, &r)) {
        snprintf(failure, failure_size, "invalid or unconverged principal creep solve");
        return 1;
    }
    const double *elastic = r.elastic, *stress = r.stress, *tangent_deviator = r.v;
    const double creep_time = r.a;
    const int branch_index = r.branch_index;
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
    for (int column = 0; tangent_required && column < 3; column++) {
        double dm = column < 2 ? .5 : 0.,
               dd = column == 0 ? .5 : (column == 1 ? -.5 : 0.),
               ds = column == 2 ? .5 : 0.;
        double dr = axis_diff * dd + axis_shear * ds, delta_trial[3] = {0., 0., 0.},
               delta_elastic[3], delta_stress[3];
        delta_trial[low_index] = dm - dr;
        delta_trial[high_index] = dm + dr;
        principal(delta_trial, delta_elastic, branch_index, creep_time, degradation, nu);
        stress_branch(delta_elastic, branch_index, degradation, nu, delta_stress);
        if (r.factor != 0.) {
            double qd = 0.;
            for (int j = 0; j < 3; j++)
                qd += tangent_deviator[j] * delta_trial[j];
            qd *= r.factor;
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
    for (int j = 0; j < (tangent_required ? 15 : 6); j++) {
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
    int tangent = 1;
    if (!PyArg_ParseTuple(args, "OOddd|p:update", &input, &output, &dt, &nu, &theta, &tangent))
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
            if (material(src + 7*i, dst + 15*i, dt, nu, theta, tangent, failure, sizeof(failure))) {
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
