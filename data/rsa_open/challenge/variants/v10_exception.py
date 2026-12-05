"""v10: v02 plus an exception use of words. A speaker may use a word for an object that lacks it ("the one without
it"), as informative as that reading is (how few objects lack the word), at relative weight rho; the listener weighs
both readings of what it hears."""

import jax.numpy as jnp
import numpyro.distributions as dist
from memo import memo

from src.rsa.memo_kit import EPS, at, softmax_prior, vec

PARAMS = {
    "alpha": dist.LogNormal(0.0, 1.0),
    "epsilon": dist.Beta(1.0, 5.0),
    "rho": dist.Beta(1.0, 5.0),
    "lambda_sim": dist.LogNormal(0.0, 1.0),
    "w_singleton": dist.Normal(0.0, 1.0),
    "w_distinct": dist.Normal(0.0, 1.0),
    "w_features": dist.Normal(0.0, 1.0),
    "w_color": dist.Normal(0.0, 1.0),
    "w_familiar": dist.Normal(0.0, 2.0),
}


@memo
def S[u: UTT, r: OBJ](epsilon, lex: ..., use: ...):
    speaker: knows(r)
    speaker: chooses(m in UTT, wpp=at(use, m, r))
    speaker: chooses(u in UTT, wpp=(1.0 - epsilon) * (u == m) + epsilon * at(lex, u, r))
    return Pr[speaker.u == u]


@memo
def L[u: UTT, r: OBJ](epsilon, lex: ..., use: ..., prior: ...):
    listener: thinks[
        speaker: given(r in OBJ, wpp=vec(prior, r)),
        speaker: chooses(u in UTT, wpp=S[u, r](epsilon, lex, use)),
    ]
    listener: observes [speaker.u] is u
    listener: chooses(r in OBJ, wpp=Pr[speaker.r == r])
    return Pr[listener.r == r]


def parts(params, ctx):
    real = (1.0 - ctx.is_sink)[:, None]
    lacks = (1.0 - ctx.lex) * real
    diffs = jnp.abs(ctx.lex[:, :, None] - ctx.lex[:, None, :]) * real[:, :, None]
    total_dist = (jnp.sum(diffs, axis=0) + jnp.abs(ctx.grayscale[:, None] - ctx.grayscale[None, :])
                  + jnp.abs(ctx.familiarization[:, None] - ctx.familiarization[None, :]))
    is_singleton = jnp.where(jnp.sum(total_dist == 0, axis=1) == 1, 1.0, 0.0)
    distinct = jnp.sum(diffs, axis=(0, 2))
    prior = softmax_prior(
        params["w_singleton"] * is_singleton + params["w_distinct"] * distinct
        + params["w_features"] * ctx.feature_count
        + params["w_color"] * (1.0 - ctx.grayscale) + params["w_familiar"] * ctx.familiarization)
    sim = jnp.exp(-params["lambda_sim"] * total_dist)
    use = (ctx.lex * jnp.maximum(ctx.lex @ sim, 1.0) ** -params["alpha"]
           + params["rho"] * lacks * jnp.maximum(lacks @ sim, 1.0) ** -params["alpha"])
    return prior, use


def listener(params, ctx):
    prior, use = parts(params, ctx)
    heard = L(params["epsilon"], ctx.lex, use, prior)[ctx.utterance]
    return jnp.where(ctx.is_prior > 0, prior, heard)


def speaker(params, ctx):
    prior, use = parts(params, ctx)
    says = (S(params["epsilon"], ctx.lex, use) + EPS) * (1.0 - ctx.is_sink)[:, None]
    return says / jnp.sum(says, axis=0, keepdims=True)
