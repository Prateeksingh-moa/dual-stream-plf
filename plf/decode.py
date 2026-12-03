"""Phone decoding from frame log-posteriors: Viterbi over a fully connected
phone loop with a fixed phone-switch penalty (suppresses frame-level flicker)."""
import numpy as np

from .phonology import PHONES

SIL_ID = PHONES.index("SIL")


def viterbi(logp, switch_penalty):
    """logp: (T, P) log-posteriors -> best phone id per frame."""
    T, P = logp.shape
    delta = logp[0].copy()
    back = np.zeros((T, P), dtype=np.int32)
    for t in range(1, T):
        best = int(delta.argmax())
        stay, switch = delta, delta[best] - switch_penalty
        use_switch = switch > stay
        back[t] = np.where(use_switch, best, np.arange(P))
        delta = np.where(use_switch, switch, stay) + logp[t]
    path = np.empty(T, dtype=np.int32)
    path[-1] = int(delta.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def to_phones(path):
    """Collapse repeats and drop silence -> list of phone symbols."""
    out, prev = [], None
    for i in path:
        if i != prev and i != SIL_ID:
            out.append(PHONES[i])
        prev = i
    return out
