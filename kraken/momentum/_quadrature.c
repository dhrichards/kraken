/* Maxwell–Glen update shared by the plane-strain and volume mappings. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <float.h>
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

/* Both dimensional mappings use the same pressure-shifted principal strains.
   a = dt ((1-theta) fluidity + theta dev(s):dev(s)/2).
   The implicit correction to the tangent is -factor * v (x) v in this basis.
   theta = 0 includes linear Glen creep (fluidity = 1) and lagged fluidity. */
typedef struct {
    int branch_index;
    double elastic[3], stress[3], dev[3];
    double a, factor, v[3];
} KrakenReturn;

static inline int creep_return(const double trial[3], double dt, double nu,
                               double degradation, double theta, double fluidity,
                               int tangent, KrakenReturn *r) {
    const double frozen = dt * (1. - theta) * fluidity;
    const double weight = dt * theta;
    const double creep_tolerance = 1.e-7;
    const int max_iterations = 80;
    int final_evaluation = 0;
    r->a = frozen;
    r->factor = 0.;
    if (!isfinite(frozen) || frozen < 0. || !isfinite(weight) || weight < 0.)
        return 0;
    /* Match the plane-strain Newton iteration. Test the *correction*, then
       re-evaluate stress and tangent at the corrected creep time. The final
       evaluation does not consume one of the 80 Newton corrections. */
    for (int iteration = 0; ; ++iteration) {
        if (response(trial, r->a, degradation, nu, &r->branch_index, r->elastic, r->stress))
            return 0;
        double mean = (r->stress[0] + r->stress[1] + r->stress[2]) / 3.;
        double invariant = 0.;
        for (int j = 0; j < 3; j++) {
            r->dev[j] = r->stress[j] - mean;
            invariant += .5 * r->dev[j] * r->dev[j];
        }
        if (!isfinite(invariant))
            return 0;
        if (theta == 0. || (final_evaluation && !tangent)) {
            r->v[0] = r->v[1] = r->v[2] = 0.;
            return 1;
        }
        double w[3], tangent_invariant = 0.;
        principal(r->dev, w, r->branch_index, r->a, degradation, nu);
        stress_branch(w, r->branch_index, degradation, nu, r->v);
        for (int j = 0; j < 3; j++)
            tangent_invariant += r->dev[j] * r->v[j];
        const double df = 1. + weight * tangent_invariant;
        if (!(df > 0.) || !isfinite(df))
            return 0;
        r->factor = weight / df;
        if (final_evaluation)
            return 1;
        const double delta = (frozen + weight * invariant - r->a) / df;
        if (!isfinite(delta) || !isfinite(r->a + delta))
            return 0;
        if (delta == 0.)
            return 1;
        final_evaluation = fabs(delta) < creep_tolerance * (1. + r->a);
        if (!final_evaluation && iteration + 1 == max_iterations)
            return 0;
        r->a = fmax(frozen, r->a + delta);
    }
}

/* Plane strain. Only the in-plane stress and 3x3 tangent are stored. */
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

static PyObject *plane_strain(PyObject *self, PyObject *args) {
    Py_buffer trial, result;
    double dt, nu, theta;
    PyObject *input, *output;
    int tangent = 1;
    if (!PyArg_ParseTuple(args, "OOddd|p:plane_strain", &input, &output, &dt, &nu, &theta, &tangent))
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
        if (failed_row >= 0)
            PyErr_Format(PyExc_RuntimeError, "local quadrature point %zd: %s", failed_row, failure);
        else
            status = PyBool_FromLong(failed_row < 0);
    }
    PyBuffer_Release(&result);
    PyBuffer_Release(&trial);
    return status;
}

/* Three dimensional version of Kraken's four-branch no-tension law.
 * Engineering strain = (xx, yy, zz, 2yz, 2xz, 2xy). The work-conjugate
 * stress has physical shear entries. No BLAS or external eigensolver.
 */
static const int ii[6] = {0, 1, 2, 1, 0, 0}, jj[6] = {0, 1, 2, 2, 2, 1};

/* Orthogonal Jacobi rotations. Columns of V are the principal axes. */
static int axes(const double *e, double *a, double V[3][3]) {
    double A[3][3] = {
        {e[0], .5 * e[5], .5 * e[4]}, {.5 * e[5], e[1], .5 * e[3]}, {.5 * e[4], .5 * e[3], e[2]}};
    double scale = 0.;
    for (int k = 0; k < 6; k++)
        scale = fmax(scale, fabs(e[k]));
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            V[i][j] = (i == j);
    for (int sweep = 0; sweep < 12; sweep++) {
        int done = 1;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                double b = A[p][q];
                if (fabs(b) <= 4. * DBL_EPSILON * scale)
                    continue;
                done = 0;
                double r = (A[q][q] - A[p][p]) / (2. * b);
                double t = copysign(1. / (fabs(r) + sqrt(1. + r * r)), r);
                double c = 1. / sqrt(1. + t * t), s = t * c;
                A[p][p] -= b * t;
                A[q][q] += b * t;
                A[p][q] = A[q][p] = 0.;
                int k = 3 - p - q;
                double x = A[k][p], y = A[k][q];
                A[k][p] = A[p][k] = c * x - s * y;
                A[k][q] = A[q][k] = s * x + c * y;
                for (int i = 0; i < 3; i++) {
                    x = V[i][p];
                    y = V[i][q];
                    V[i][p] = c * x - s * y;
                    V[i][q] = s * x + c * y;
                }
            }
        if (done)
            break;
        if (sweep == 11)
            return 0;
    }
    for (int i = 0; i < 3; i++)
        a[i] = A[i][i];
    for (int i = 0; i < 2; i++)
        for (int j = i + 1; j < 3; j++)
            if (a[i] > a[j]) {
                double t = a[i];
                a[i] = a[j];
                a[j] = t;
                for (int k = 0; k < 3; k++) {
                    t = V[k][i];
                    V[k][i] = V[k][j];
                    V[k][j] = t;
                }
            }
    return 1;
}

/* Backward Euler. Solve the scalar creep equation in the principal
   frame of the *trial* strain. Creep is isochoric, so the pressure offset
   in the physical stress cancels from the flow law. The elastic predictor
   supplied here already excludes the previously accepted viscous strain. */
static int maxwell_point(const double *in, double *stress, double *D, double *energy,
                         double *increment, double nu, double dt, double theta, double fluidity) {
    double t[3], V[3][3], w[3];
    for (int k = 0; k < 8; k++)
        if (!isfinite(in[k]))
            return 0;
    if (!axes(in, t, V))
        return 0;
    const double g = in[6], p = in[7];
    if (g < 0.)
        return 0;
    KrakenReturn r;
    if (!creep_return(t, dt, nu, g, theta, fluidity, D != NULL, &r))
        return 0;
    const int b = r.branch_index;
    const double a = r.a, *e = r.elastic, *s = r.stress, *dev = r.dev, *v = r.v;
    double undamaged[3], negative[3], P[3][6];
    stress_branch(e, b, 1., nu, undamaged);
    stress_branch(e, b, 0., nu, negative);
    double psi = 0.;
    for (int i = 0; i < 3; i++)
        psi += .5 * e[i] * (undamaged[i] - negative[i]);
    if (!isfinite(psi))
        return 0;
    *energy = fmax(0., psi);
    for (int k = 0; k < 6; k++) {
        double sk = k < 3 ? -p : 0., q = 0.;
        for (int i = 0; i < 3; i++) {
            P[i][k] = V[ii[k]][i] * V[jj[k]][i];
            sk += P[i][k] * s[i];
            q += P[i][k] * dev[i];
        }
        stress[k] = sk;
        increment[k] = a * q * (k < 3 ? 1. : 2.);
    }
    if (!D)
        return 1;
    /* Normal block. The rank-one term accounts for the implicit dependence
       of the creep multiplier on all three principal stretches. */
    double J[3][3], M[3][6];
    for (int j = 0; j < 3; j++) {
        double col[3] = {0.}, ds[3];
        col[j] = 1.;
        principal(col, w, b, a, g, nu);
        stress_branch(w, b, g, nu, ds);
        for (int i = 0; i < 3; i++)
            J[i][j] = ds[i] - r.factor * v[i] * v[j];
    }
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 6; k++)
            M[i][k] = J[i][0] * P[0][k] + J[i][1] * P[1][k] + J[i][2] * P[2][k];
    for (int k = 0; k < 6; k++)
        for (int l = k; l < 6; l++)
            D[6 * k + l] = P[0][k] * M[0][l] + P[1][k] * M[1][l] + P[2][k] * M[2][l];
    /* Off-diagonal spectral derivative, with the repeated-root limit. */
    double scale = fabs(t[0]) + fabs(t[1]) + fabs(t[2]);
    for (int i = 0; i < 2; i++)
        for (int j = i + 1; j < 3; j++) {
            double gap = t[i] - t[j], W[6];
            double ratio = fabs(gap) > 1.e-9 * scale ? (s[i] - s[j]) / gap
                                                     : .5 * (J[i][i] + J[j][j] - J[i][j] - J[j][i]);
            for (int k = 0; k < 6; k++)
                W[k] = V[ii[k]][i] * V[jj[k]][j] + V[ii[k]][j] * V[jj[k]][i];
            for (int k = 0; k < 6; k++)
                for (int l = k; l < 6; l++)
                    D[6 * k + l] += .5 * ratio * W[k] * W[l];
        }
    for (int k = 1; k < 6; k++)
        for (int l = 0; l < k; l++)
            D[6 * k + l] = D[6 * l + k];
    return 1;
}

static PyObject *volume(PyObject *self, PyObject *args) {
    /* Optional theta and lagged fluidity use the same convention as in 2D. */
    PyObject *obj[6] = {NULL, NULL, NULL, NULL, NULL, Py_None};
    Py_buffer buf[6] = {{0}};
    const int widths[6] = {8, 6, 36, 1, 6, 1};
    int ok = 0;
    double nu, dt, theta = 1.;
    if (!PyArg_ParseTuple(args, "OOOOOdd|dO:volume", &obj[0], &obj[1], &obj[2],
                          &obj[3], &obj[4], &nu, &dt, &theta, &obj[5]))
        return NULL;
    if (!(nu > 0. && nu < .5 && dt >= 0. && isfinite(dt) && theta >= 0. && theta <= 1.)) {
        PyErr_SetString(PyExc_ValueError, "Need 0 < nu < 0.5, finite dt >= 0 and 0 <= theta <= 1");
        return NULL;
    }
    Py_ssize_t n = 0;
    for (int i = 0; i < 6; i++) {
        if ((i == 2 || i == 5) && obj[i] == Py_None)
            continue;
        if (PyObject_GetBuffer(obj[i], &buf[i],
                               PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (i && i != 5 ? PyBUF_WRITABLE : 0)) < 0)
            goto release;
        if (i == 0)
            n = buf[0].len / (8 * sizeof(double));
        if (strcmp(buf[i].format, "d") ||
            buf[i].len != n * widths[i] * (Py_ssize_t)sizeof(double)) {
            PyErr_SetString(PyExc_ValueError, "Expected sized contiguous float64 buffers");
            goto release;
        }
    }
    for (Py_ssize_t j = 0; j < n; j++) {
        if (!maxwell_point((double *)buf[0].buf + 8 * j, (double *)buf[1].buf + 6 * j,
                           buf[2].buf ? (double *)buf[2].buf + 36 * j : NULL,
                           (double *)buf[3].buf + j, (double *)buf[4].buf + 6 * j, nu, dt, theta,
                           buf[5].buf ? ((double *)buf[5].buf)[j] : 1.)) {
            PyErr_Format(PyExc_FloatingPointError, "Maxwell update failed at quadrature point %zd", j);
            goto release;
        }
    }
    ok = 1;
release:
    for (int i = 0; i < 6; i++)
        if (buf[i].obj)
            PyBuffer_Release(&buf[i]);
    if (!ok)
        return NULL;
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"plane_strain", plane_strain, METH_VARARGS, "Compute plane-strain increments, stresses and tangents."},
    {"volume", volume, METH_VARARGS, "Compute 3D stress, tangent, driving energy and viscous increment."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_quadrature", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__quadrature(void) {
    return PyModule_Create(&definition);
}
