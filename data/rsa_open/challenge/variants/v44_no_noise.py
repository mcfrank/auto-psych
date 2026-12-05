"""v44: v40 without speaker noise."""

import jax.numpy as jnp
import numpyro.distributions as dist
from memo import memo

from src.rsa.memo_kit import EPS, at, softmax_prior, vec

PARAMS = {
    "alpha": dist.LogNormal(0.0, 1.0),
    "w_singleton": dist.Normal(0.0, 1.0),
    "w_distinct": dist.Normal(0.0, 1.0),
    "w_features": dist.Normal(0.0, 1.0),
    "w_valence": dist.Normal(0.0, 1.0),
    "w_gray": dist.Normal(0.0, 1.0),
    "w_familiar": dist.Normal(0.0, 2.0),
}


@memo
def S[u: UTT, r: OBJ](fit: ...):
    speaker: knows(r)
    speaker: chooses(u in UTT, wpp=at(fit, u, r))
    return Pr[speaker.u == u]


@memo
def L[u: UTT, r: OBJ](fit: ..., prior: ...):
    listener: thinks[
        speaker: given(r in OBJ, wpp=vec(prior, r)),
        speaker: chooses(u in UTT, wpp=S[u, r](fit)),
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
    return jnp.where(ctx.is_prior > 0, prior, L(fit, prior)[ctx.utterance])


def speaker(params, ctx):
    says = (S(scene(params, ctx)[0]) + EPS) * (1.0 - ctx.is_sink)[:, None]
    return says / jnp.sum(says, axis=0)
