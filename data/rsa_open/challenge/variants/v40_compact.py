"""v40: v30 rewritten compactly, with three simplifications: every competitor a word is true of counts fully (no
similarity weighting), objects are compared on their words alone, and noise is the relative weight of saying another
true word than the one intended.

A pragmatic listener (depth 1) with a salience prior, inverting a noisy speaker.
- Prior: an object is more likely to be meant if no other object is identical to it, the more its words differ from
  the other objects', and by its number of words (more so under a favourite framing, less under a least-favourite
  one), its colour, and how often it was seen in familiarization.
- Speaker: intends a word true of the target, the fewer objects it is true of the better (rationality alpha), and may
  say another true word instead (noise). Production data are scored on this speaker.
"""

import jax.numpy as jnp
import numpyro.distributions as dist
from memo import memo

from src.rsa.memo_kit import EPS, at, softmax_prior, vec

PARAMS = {
    "alpha": dist.LogNormal(0.0, 1.0),
    "noise": dist.Beta(1.0, 5.0),
    "w_singleton": dist.Normal(0.0, 1.0),
    "w_distinct": dist.Normal(0.0, 1.0),
    "w_features": dist.Normal(0.0, 1.0),
    "w_valence": dist.Normal(0.0, 1.0),
    "w_gray": dist.Normal(0.0, 1.0),
    "w_familiar": dist.Normal(0.0, 2.0),
}


@memo
def S[u: UTT, r: OBJ](noise, lex: ..., fit: ...):
    speaker: knows(r)
    speaker: chooses(m in UTT, wpp=at(fit, m, r))
    speaker: chooses(u in UTT, wpp=at(lex, u, r) * noise ** (u != m))
    return Pr[speaker.u == u]


@memo
def L[u: UTT, r: OBJ](noise, lex: ..., fit: ..., prior: ...):
    listener: thinks[
        speaker: given(r in OBJ, wpp=vec(prior, r)),
        speaker: chooses(u in UTT, wpp=S[u, r](noise, lex, fit)),
    ]
    listener: observes [speaker.u] is u
    listener: chooses(r in OBJ, wpp=Pr[speaker.r == r])
    return Pr[listener.r == r]


def scene(params, ctx):
    apart = jnp.sum(jnp.abs(ctx.lex[:, :, None] - ctx.lex[:, None, :]), axis=0)
    prior = softmax_prior(
        params["w_singleton"] * (jnp.sum(apart == 0, axis=1) == 1)
        + params["w_distinct"] * jnp.sum(apart, axis=1)
        + (params["w_features"] + params["w_valence"] * ctx.valence) * ctx.feature_count
        + params["w_gray"] * ctx.grayscale + params["w_familiar"] * ctx.familiarization)
    fit = ctx.lex * jnp.sum(ctx.lex, axis=1, keepdims=True) ** -params["alpha"]
    return fit, prior


def listener(params, ctx):
    fit, prior = scene(params, ctx)
    return jnp.where(ctx.is_prior > 0, prior, L(params["noise"], ctx.lex, fit, prior)[ctx.utterance])


def speaker(params, ctx):
    says = (S(params["noise"], ctx.lex, scene(params, ctx)[0]) + EPS) * (1.0 - ctx.is_sink)[:, None]
    return says / jnp.sum(says, axis=0)
