"""v86: v60 with every salience weight separate once a word is heard (how far prior and word trials disagree)."""

import jax.numpy as jnp
import numpyro.distributions as dist
from memo import memo

from src.rsa.memo_kit import EPS, at, softmax_prior, vec

PARAMS = {
    "alpha": dist.LogNormal(0.0, 1.0),
    "noise": dist.Beta(1.0, 5.0),
    "blur": dist.LogNormal(0.0, 1.0),
    "w_singleton": dist.Normal(0.0, 1.0),
    "w_distinct": dist.Normal(0.0, 1.0),
    "w_features": dist.Normal(0.0, 1.0),
    "h_features": dist.Normal(0.0, 1.0),
    "h_singleton": dist.Normal(0.0, 1.0),
    "h_distinct": dist.Normal(0.0, 1.0),
    "w_valence": dist.Normal(0.0, 1.0),
}


@memo
def S[u: UTT, r: OBJ](noise, lex: ..., fit: ..., words: ...):
    speaker: knows(r)
    speaker: chooses(m in UTT, wpp=at(fit, m, r))
    speaker: chooses(u in UTT, wpp=(1.0 - noise) * (u == m) + noise * at(lex, u, r) / vec(words, r))
    return Pr[speaker.u == u]


@memo
def L[u: UTT, r: OBJ](noise, lex: ..., fit: ..., words: ..., prior: ...):
    listener: thinks[
        speaker: given(r in OBJ, wpp=vec(prior, r)),
        speaker: chooses(u in UTT, wpp=S[u, r](noise, lex, fit, words)),
    ]
    listener: observes [speaker.u] is u
    listener: chooses(r in OBJ, wpp=Pr[speaker.r == r])
    return Pr[listener.r == r]


def scene(params, ctx):
    apart = jnp.sum(jnp.abs(ctx.lex[:, :, None] - ctx.lex[:, None, :]), axis=0)
    lone = jnp.sum(apart == 0, axis=1) == 1
    near = jnp.mean(apart, axis=1)
    prior = softmax_prior(params["w_singleton"] * lone + params["w_distinct"] * near
                          + (params["w_features"] + params["w_valence"] * ctx.valence) * ctx.feature_count)
    heard = softmax_prior(params["h_singleton"] * lone + params["h_distinct"] * near
                          + (params["h_features"] + params["w_valence"] * ctx.valence) * ctx.feature_count)
    fit = ctx.lex * jnp.maximum(ctx.lex @ jnp.exp(-params["blur"] * apart), 1.0) ** -params["alpha"]
    return fit, prior, heard


def listener(params, ctx):
    fit, prior, heard = scene(params, ctx)
    return jnp.where(ctx.is_prior > 0, prior, L(params["noise"], ctx.lex, fit, jnp.sum(ctx.lex, axis=0), heard)[ctx.utterance])


def speaker(params, ctx):
    says = (S(params["noise"], ctx.lex, scene(params, ctx)[0], jnp.sum(ctx.lex, axis=0)) + EPS) * (1.0 - ctx.is_sink)[:, None]
    return says / jnp.sum(says, axis=0)
