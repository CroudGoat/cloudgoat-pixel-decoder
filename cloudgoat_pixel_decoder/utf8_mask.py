"""RFC 3629 strict UTF-8 byte state machine for generation-time masking.

State: None = ground (a new character may start), or (k, lo, hi) =
k continuation bytes remain and the NEXT byte must lie in [lo, hi]
(subsequent continuations, if any, use [0x80, 0xBF]).

The special second-byte ranges implement RFC 3629 / Unicode:
  E0 -> A0..BF (no overlong), ED -> 80..9F (no surrogates),
  F0 -> 90..BF (no overlong), F4 -> 80..8F (<= U+10FFFF).
Forbidden leads: 80..BF (stray continuation), C0, C1 (overlong),
F5..FF (out of range).
"""

GROUND = None


def _lead_state(b):
    """State after consuming lead byte b in ground, or False if the
    byte cannot start/continue a character in ground."""
    if b < 0x80:
        return GROUND
    if 0xC2 <= b <= 0xDF:
        return (1, 0x80, 0xBF)
    if b == 0xE0:
        return (2, 0xA0, 0xBF)
    if 0xE1 <= b <= 0xEC or 0xEE <= b <= 0xEF:
        return (2, 0x80, 0xBF)
    if b == 0xED:
        return (2, 0x80, 0x9F)
    if b == 0xF0:
        return (3, 0x90, 0xBF)
    if 0xF1 <= b <= 0xF3:
        return (3, 0x80, 0xBF)
    if b == 0xF4:
        return (3, 0x80, 0x8F)
    return False


def transition(state, b):
    """(ok, new_state): consume byte b in state."""
    if state is GROUND:
        s = _lead_state(b)
        if s is False:
            return False, state
        return True, s
    k, lo, hi = state
    if lo <= b <= hi:
        if k == 1:
            return True, GROUND
        return True, (k - 1, 0x80, 0xBF)
    return False, state


def allowed_bytes(state):
    if state is GROUND:
        return [b for b in range(256) if _lead_state(b) is not False]
    _, lo, hi = state
    return list(range(lo, hi + 1))


def classify_error(state, b):
    """Category string for byte b rejected in state."""
    if state is GROUND:
        if 0x80 <= b <= 0xBF:
            return "stray_continuation"
        if b in (0xC0, 0xC1):
            return "overlong_lead"
        return "invalid_lead"          # F5..FF
    _, lo, hi = state
    if 0x80 <= b <= 0xBF:
        return "special_range"         # E0/ED/F0/F4 second-byte violation
    return "missing_continuation"


def fold_state(data):
    """State after consuming data (bytes), resynchronising on errors
    the way a decoder would: an invalid byte resets to ground and is
    reprocessed there; if still invalid it is skipped in ground."""
    state = GROUND
    for b in data:
        ok, state = transition(state, b)
        if not ok:
            state = GROUND
            ok, state = transition(state, b)
            if not ok:
                state = GROUND
    return state


def analyze(prompt, gen):
    """Walk gen starting from the folded prompt state.
    Returns (errors, end_state): errors are dicts with byte offset in
    gen, category, and the byte value. Resyncs after each error so
    multiple errors per sample are counted."""
    state = fold_state(prompt)
    errors = []
    for i, b in enumerate(gen):
        ok, ns = transition(state, b)
        if ok:
            state = ns
        else:
            errors.append({"offset": i, "byte": b,
                           "category": classify_error(state, b),
                           "in_first_pixel": i < 3})
            state = GROUND
            ok, state = transition(state, b)
            if not ok:
                state = GROUND
    return errors, state


def confirmed_len(prompt, gen):
    """Length of the longest prefix of gen that ends in ground state
    when walked (with resync) from the folded prompt state: the
    'confirmed' part, excluding a trailing incomplete character."""
    state = fold_state(prompt)
    last_ground = 0
    for i, b in enumerate(gen):
        ok, ns = transition(state, b)
        if ok:
            state = ns
        else:
            state = GROUND
            ok, state = transition(state, b)
            if not ok:
                state = GROUND
        if state is GROUND:
            last_ground = i + 1
    return last_ground
