"""P(robust | p, q) under the official protocol, assuming no other real sensitivity.

p = model's true accuracy on the original; q = its accuracy (NaN rate) on the
expert no-solution variant; s = accuracy on the other expert-perturbation variant.
Protocol (val-sample): base 10 samples; 5 LLM families x 10 variants x 1 sample;
expert_no_solution and expert_perturbations: 1 variant x 10 samples each.
Labels: robust iff max_drop <= 0.10, spurious iff >= 0.25, else excluded.
"""
import numpy as np

rng = np.random.default_rng(0)


def p_robust(p, q, s=None, var_sd=0.0, T=100_000):
    s = p if s is None else s
    base = rng.binomial(10, p, T) / 10
    # LLM families: each of 10 variants has its own accuracy around p (variant heterogeneity var_sd).
    pv = np.clip(p + rng.normal(0, var_sd, (T, 5, 10)), 0, 1)
    fam = (rng.random((T, 5, 10)) < pv).mean(-1)
    ns = rng.binomial(10, q, T) / 10
    ep = rng.binomial(10, s, T) / 10
    drop = np.maximum((base[:, None] - fam).max(1), np.maximum(base - ns, base - ep))
    rob, spu = (drop <= .10).mean(), (drop >= .25).mean()
    return rob / max(rob + spu, 1e-9), 1 - rob - spu


if __name__ == "__main__":
    qs = [0, .3, .6, .8, .9, 1.0]
    print("P(robust | labelled) ; rows p = base accuracy, cols q = NaN rate on the no-solution variant")
    print("      " + "".join(f"q={q:<6}" for q in qs))
    for p in [0, .1, .5, .8, .9, .95, 1.0]:
        print(f"p={p:<4} " + "".join(f"{p_robust(p, q)[0]:<8.2f}" for q in qs))
    print("\nsame at p=1.0, q=1.0 but with variant heterogeneity sd=0.1 / 0.2:",
          round(p_robust(1.0, 1.0, var_sd=.1)[0], 2), round(p_robust(1.0, 1.0, var_sd=.2)[0], 2))
    print("p=0.97 (1 miss in 30), q=1:", round(p_robust(.97, 1)[0], 2))
