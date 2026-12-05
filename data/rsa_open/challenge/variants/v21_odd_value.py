"""v21: v02 plus an odd-one-out reading in the listener: with probability rho it takes the word to point at an object whose value on that feature no other object shares."""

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
def S[u: UTT, r: OBJ](alpha, epsilon, lex: ..., util: ...):
    speaker: knows(r)
    speaker: chooses(m in UTT, wpp=at(lex, m, r) * exp(alpha * at(util, m, r)))
    speaker: chooses(u in UTT, wpp=at(lex, u, r) * ((1.0 - epsilon) * (u == m) + epsilon))
    return Pr[speaker.u == u]


@memo
def L[u: UTT, r: OBJ](alpha, epsilon, lex: ..., util: ..., prior: ...):
    listener: thinks[
        speaker: given(r in OBJ, wpp=vec(prior, r)),
        speaker: chooses(u in UTT, wpp=S[u, r](alpha, epsilon, lex, util)),
    ]
    listener: observes [speaker.u] is u
    listener: chooses(r in OBJ, wpp=Pr[speaker.r == r])
    return Pr[listener.r == r]


def parts(params, ctx):
    real = 1.0 - ctx.is_sink
    diffs = jnp.abs(ctx.lex[:, :, None] - ctx.lex[:, None, :]) * real[:, None, None]
    total_dist = (jnp.sum(diffs, axis=0) + jnp.abs(ctx.grayscale[:, None] - ctx.grayscale[None, :])
                  + jnp.abs(ctx.familiarization[:, None] - ctx.familiarization[None, :]))
    is_singleton = jnp.where(jnp.sum(total_dist == 0, axis=1) == 1, 1.0, 0.0)
    distinct = jnp.sum(diffs, axis=(0, 2))
    prior = softmax_prior(
        params["w_singleton"] * is_singleton + params["w_distinct"] * distinct
        + params["w_features"] * ctx.feature_count
        + params["w_color"] * (1.0 - ctx.grayscale) + params["w_familiar"] * ctx.familiarization)
    sim = jnp.exp(-params["lambda_sim"] * total_dist)
    util = jnp.log(ctx.lex / (ctx.lex @ sim + EPS) + EPS)
    return prior, util


def listener(params, ctx):
    prior, util = parts(params, ctx)
    heard = L(params["alpha"], params["epsilon"], ctx.lex, util, prior)[ctx.utterance]
    has = ctx.lex[ctx.utterance]
    odd = jnp.where(jnp.sum(has[:, None] == has[None, :], axis=1) == 1, 1.0, 0.0)
    heard = jnp.where(jnp.sum(odd) > 0, (1.0 - params["rho"]) * heard + params["rho"] * odd / jnp.maximum(jnp.sum(odd), 1.0), heard)
    return jnp.where(ctx.is_prior > 0, prior, heard)


def speaker(params, ctx):
    prior, util = parts(params, ctx)
    says = (S(params["alpha"], params["epsilon"], ctx.lex, util) + EPS) * (1.0 - ctx.is_sink)[:, None]
    return says / jnp.sum(says, axis=0, keepdims=True)
