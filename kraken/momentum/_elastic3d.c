/* Three dimensional version of Kraken's four-branch no-tension law.
 * Engineering strain = (xx, yy, zz, 2yz, 2xz, 2xy). The work-conjugate
 * stress has physical shear entries. No BLAS or external eigensolver.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <float.h>
#include <string.h>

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

/* In shifted principal strain e, psi+ has the form
 * m*psi(e) + b/2 (v:e)^2. Only one extremal eigenprojector is
 * needed in the two mixed branches. psi+ is computed BEFORE degradation.
 * Input fields e (already shifted), g and crack pressure. */
static int point(const double *in, double *stress, double *D, double *energy, double nu) {
    double e[3], V[3][3];
    for (int i = 0; i < 8; i++)
        if (!isfinite(in[i]))
            return 0;
    if (!axes(in, e, V))
        return 0;
    const double tr = in[0] + in[1] + in[2], lam = 2. * nu / (1. - 2. * nu);
    const double g = in[6], p = in[7], mod = 2. * (1. + nu);
    double psi = .5 * lam * tr * tr + e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
    double m = 0., b = 0., alpha = 0., beta = 0., dot = 0.;
    int r = -1;
    if (e[0] > 0.)
        m = 1.;
    else if (e[1] + nu * e[0] > 0.) {
        m = 1.;
        b = -mod;
        r = 0;
        beta = 1.;
        dot = e[0];
    } else if ((1. - nu) * e[2] + nu * (e[0] + e[1]) > 0.) {
        b = mod / ((1. - 2. * nu) * (1. - nu * nu));
        r = 2;
        alpha = nu;
        beta = 1. - 2. * nu;
        dot = alpha * tr + beta * e[2];
    }
    *energy = fmax(0., m * psi + .5 * b * dot * dot);
    /* Compute degraded stress in the shifted frame, then remove p I. */
    double a = m ? g : 1., h = (g - 1.) * b, v[6] = {0.};
    for (int k = 0; k < 6; k++) {
        if (r >= 0)
            v[k] = alpha * (k < 3) + beta * V[ii[k]][r] * V[jj[k]][r];
        stress[k] = a * (k < 3 ? 2. * in[k] + lam * tr : in[k]) + h * dot * v[k] - (k < 3 ? p : 0.);
    }
    if (!D)
        return isfinite(*energy);
    for (int k = 0; k < 6; k++)
        for (int j = 0; j < 6; j++) {
            D[6 * k + j] = a * ((k == j ? (k < 3 ? 2. : 1.) : 0.) + (k < 3 && j < 3 ? lam : 0.)) +
                           h * v[k] * v[j];
        }
    /* Differentiate the eigenprojector. At an exactly repeated extremum
       on a switching surface use a bounded generalised derivative. */
    if (r >= 0 && h != 0.)
        for (int t = 0; t < 3; t++)
            if (r != t) {
                double gap = e[r] - e[t];
                if (fabs(gap) <= 32. * DBL_EPSILON * (fabs(e[0]) + fabs(e[1]) + fabs(e[2])))
                    continue;
                double factor = .5 * h * dot * beta / gap, w[6];
                for (int k = 0; k < 6; k++)
                    w[k] = V[ii[k]][r] * V[jj[k]][t] + V[ii[k]][t] * V[jj[k]][r];
                for (int k = 0; k < 6; k++)
                    for (int j = 0; j < 6; j++)
                        D[6 * k + j] += factor * w[k] * w[j];
            }
    return isfinite(*energy);
}

static PyObject *update(PyObject *self, PyObject *args) {
    PyObject *obj[4];
    Py_buffer buf[4] = {{0}};
    int widths[4] = {8, 6, 36, 1}, ok = 0;
    double nu;
    if (!PyArg_ParseTuple(args, "OOOOd", &obj[0], &obj[1], &obj[2], &obj[3], &nu))
        return NULL;
    if (!(nu > 0. && nu < .5)) {
        PyErr_SetString(PyExc_ValueError, "Need 0 < nu < 0.5");
        return NULL;
    }
    Py_ssize_t n = 0;
    for (int i = 0; i < 4; i++) {
        if (i == 2 && obj[i] == Py_None)
            continue;
        if (PyObject_GetBuffer(obj[i], &buf[i],
                               PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (i ? PyBUF_WRITABLE : 0)) < 0)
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
        if (!point((double *)buf[0].buf + 8 * j, (double *)buf[1].buf + 6 * j,
                   buf[2].buf ? (double *)buf[2].buf + 36 * j : NULL, (double *)buf[3].buf + j,
                   nu)) {
            PyErr_SetString(PyExc_FloatingPointError, "Bad quadrature input or eigensystem");
            goto release;
        }
    }
    ok = 1;
release:
    for (int i = 0; i < 4; i++)
        if (buf[i].obj)
            PyBuffer_Release(&buf[i]);
    if (!ok)
        return NULL;
    Py_RETURN_NONE;
}

#include "_principal.h"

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

static PyObject *maxwell(PyObject *self, PyObject *args) {
    /* The fixed-mesh driver supplies the original seven arguments.
       Optional theta and lagged fluidity use the same convention as in 2D. */
    PyObject *obj[6] = {NULL, NULL, NULL, NULL, NULL, Py_None};
    Py_buffer buf[6] = {{0}};
    const int widths[6] = {8, 6, 36, 1, 6, 1};
    int ok = 0;
    double nu, dt, theta = 1.;
    if (!PyArg_ParseTuple(args, "OOOOOdd|dO:maxwell", &obj[0], &obj[1], &obj[2],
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
    {"update", update, METH_VARARGS, "Evaluate stress, tangent and positive energy."},
    {"maxwell", maxwell, METH_VARARGS,
     "Return stress, tangent, driving energy and viscous increment."},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_elastic3d", NULL, -1, methods};
PyMODINIT_FUNC PyInit__elastic3d(void) { return PyModule_Create(&module); }
