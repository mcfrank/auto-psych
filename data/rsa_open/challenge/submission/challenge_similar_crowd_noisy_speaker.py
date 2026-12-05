"""Similar-crowd noisy speaker with a salience prior (the cloud session's challenge entry, 2026-12-05).

A speaker picks a word for an object by how few *similar* objects share it: every object the word is true of
crowds it by exp(-blur * the number of words on which the two objects differ), and the word's fit is that crowd
to the power -alpha. With probability `noise` the speaker instead says any word that is true of the object.

A listener who hears a word inverts that speaker by Bayes' rule from a salience prior: an object with no
identical twin stands out (`w_singleton`), and so does one that differs from the others on more words
(`w_distinct`); framing the features as good or bad moves choices toward or away from objects with more of them
(`w_valence`).

With no word heard the same salience decides, and the object with the most features draws choices as well
(`w_richest`). Once a word is heard that pull is gone.
"""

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
    "w_richest": dist.Normal(0.0, 1.0),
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
    fit = ctx.lex * jnp.maximum(ctx.lex @ jnp.exp(-params["blur"] * apart), 1.0) ** -params["alpha"]
    prior = softmax_prior(
        params["w_singleton"] * (jnp.sum(apart == 0, axis=1) == 1)
        + params["w_distinct"] * jnp.mean(apart, axis=1)
        + params["w_valence"] * ctx.valence * ctx.feature_count
        + params["w_richest"] * ctx.is_prior * (ctx.feature_count == jnp.max(ctx.feature_count)))
    return fit, prior, jnp.sum(ctx.lex, axis=0)


def listener(params, ctx):
    fit, prior, words = scene(params, ctx)
    return jnp.where(ctx.is_prior > 0, prior, L(params["noise"], ctx.lex, fit, words, prior)[ctx.utterance])


def speaker(params, ctx):
    fit, prior, words = scene(params, ctx)
    says = (S(params["noise"], ctx.lex, fit, words) + EPS) * (1.0 - ctx.is_sink)[:, None]
    return says / jnp.sum(says, axis=0)
