"""A part's User Data tokens (its group's, read by sheet_reader.group_tokens()): the vocabulary (GROUP: LIGHT_FLAG,
SMOKE_FLAG, NORTH_KEY; DESIGN.md, What goes in), its parse (flags(), number(), north_of()), and unknown(), the tokens a
vocabulary does not hold. sheet_reader.declared() turns a part's tokens into the Unit's typed fields; nothing else reads them.
HEIGHT_KEY is a tile atlas's `wall` layer token (sheet_reader.read), not a group's.
"""

LIGHT_FLAG = "light"   # a part's group User Data token: the part is light, not a surface, so it gets no face map;
                       # on a `Glow` layer (sheet_reader.LAYER_TOKENS): what it marks is, the rest of the sheet is a surface;
                       # a prop's takes north=<px> with it, where that light stands
HELD_FLAG = "held"     # an actor's `Depth` layer (sheet_reader.LAYER_TOKENS): what it moves is a thing in its hands, as deep as it is thick (actors.half_depths())
SMOKE_FLAG = "smoke"   # ... the part is a column of smoke you see through: shaded, no self shadow, casts as a solid
NORTH_KEY = "north"                # ... north=<px>: the part has no foot (smoke over a fire): it rises from that north (stand_at())
GROUP = (LIGHT_FLAG, SMOKE_FLAG, NORTH_KEY + "=")    # every token a group takes; any other stops the sheet (sheet_reader.read)
HEIGHT_KEY = "height"  # a tile atlas's `wall` layer: height=<px>, how tall its walls stand above the floor


def flags(data):
    """A layer's User Data text -> its tokens: "light flat height=1.5" -> {"light", "flat", "height=1.5"}.
    Raises on a key given twice ("north=2 north=4", or the same value repeated): it is art data, and the
    tokens are a set, so which one number() met first would hang on Python's string hashing, not on the paint."""
    tokens = (data or "").split()
    keys = [t.split("=", 1)[0] for t in tokens if "=" in t]
    twice = sorted({k for k in keys if keys.count(k) > 1})
    if twice:
        raise ValueError(f"user data {data!r}: {' '.join(k + '=' for k in twice)} given more than once")
    return set(tokens)


def number(tokens, key, default, zero=False):
    """The value of a key=value token, or default. Raises on a value that is not a positive number (zero: or 0): it
    is art data. tokens come from flags(), which holds at most one token per key."""
    for t in tokens:
        if t.startswith(key + "="):
            v = float(t[len(key) + 1:])
            if not (v >= 0 if zero else v > 0):
                raise ValueError(f"{key}={v}: must be {'0 or more' if zero else 'above 0'}")
            return v
    return default


def unknown(tokens, known):
    """The tokens outside known (a flag, or a "key=" for any key=value), sorted: what a sheet may not carry."""
    return sorted(t for t in tokens if (t.split("=", 1)[0] + "=" if "=" in t else t) not in known)


def north_of(tokens):
    """A part's north= token in px (0: it stands on the ground line), or None."""
    return number(tokens, NORTH_KEY, None, zero=True)


def demo():
    """Self-check: the tokens parse, bad ones refuse."""
    assert flags(" light  smoke") == {LIGHT_FLAG, SMOKE_FLAG} and LIGHT_FLAG not in flags(None) and LIGHT_FLAG not in flags("lightish")
    assert number(flags("light height=1.5"), HEIGHT_KEY, 1.0) == 1.5 and number(flags("light"), HEIGHT_KEY, 1.0) == 1.0
    assert unknown(flags("light north=2 norht=3 flat"), GROUP) == ["flat", "norht=3"] and not unknown(flags("smoke north=0"), GROUP)
    assert number(flags("smoke north=2"), NORTH_KEY, None) == 2 and north_of(flags("light north=0")) == 0
    for bad in ("height=0", "height=x", "height=1 height=2", "smoke north=4 north=4"):
        try:
            number(flags(bad), HEIGHT_KEY, 1.0)
            assert False, bad
        except ValueError:
            pass


if __name__ == "__main__":
    demo()
