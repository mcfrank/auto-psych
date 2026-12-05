"""v46: v41 with one crowding term in the prior in place of the singleton and distinctiveness terms: an object is less salient the more objects like it the display holds, by the same similarity that weights a word's competitors."""

import jax.numpy as jnp
import numpyro.distributions as dist
from memo import memo

from src.rsa.memo_kit import EPS, at, softmax_prior, vec

PARAMS = {
    "alpha": dist.LogNormal(0.0, 1.0),
    "noise": dist.Beta(1.0, 5.0),
    "blur": dist.LogNormal(0.0, 1.0),
    "w_crowd": dist.Normal(0.0, 1.0),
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
    alike = jnp.exp(-params["blur"] * apart)
    prior = softmax_prior(
        params["w_crowd"] * jnp.sum(alike, axis=1)
        + (params["w_features"] + params["w_valence"] * ctx.valence) * ctx.feature_count
        + params["w_gray"] * ctx.grayscale + params["w_familiar"] * ctx.familiarization)
    fit = ctx.lex * (ctx.lex @ alike) ** -params["alpha"]
    return fit, prior


def listener(params, ctx):
    fit, prior = scene(params, ctx)
    return jnp.where(ctx.is_prior > 0, prior, L(params["noise"], ctx.lex, fit, prior)[ctx.utterance])


def speaker(params, ctx):
    says = (S(params["noise"], ctx.lex, scene(params, ctx)[0]) + EPS) * (1.0 - ctx.is_sink)[:, None]
    return says / jnp.sum(says, axis=0)
