#ifndef KRAKEN_PRINCIPAL_H
#define KRAKEN_PRINCIPAL_H

#include <float.h>
#include <math.h>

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

#endif
