"""Size a working image in pixels from its (width,height), preserving aspect and reducing only large references to the working short edge."""

WORKING_SHORT_EDGE = 1000
DELIVERY_PRESETS = {
    "working": WORKING_SHORT_EDGE,
    "hd": 1080,
    "2k": 1440,
    "4k": 2160,
}


def resolve_short_edge(spec):
    """Resolve a preset name ('working', 'hd', '2k', '4k') or positive integer short edge."""
    if spec is None:
        return None
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in DELIVERY_PRESETS:
            return DELIVERY_PRESETS[key]
        spec = int(key)
    if int(spec) < 1:
        raise ValueError("short edge must be positive")
    return int(spec)


def working_size(size, short_edge=WORKING_SHORT_EDGE, *, allow_upscale=False):
    short_edge = resolve_short_edge(short_edge)
    if short_edge is None:
        return tuple(size)
    if not allow_upscale and min(size) <= short_edge:
        return tuple(size)
    return tuple(round(length * short_edge / min(size)) for length in size)


def size_arguments(parser, *, native=False):
    """Add the common working-size choice to a CLI and return its mutually exclusive group."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--short-edge", type=int, default=WORKING_SHORT_EDGE, metavar="PX",
                       help="cap the working short edge in pixels (default 1000); keep smaller images at source size")
    if native:
        group.add_argument("--native", dest="short_edge", action="store_const", const=None,
                           help="use original source resolution")
    return group


def check_alignment(source, reference, target, method, name, notes=None):
    """Allow one pixel of aspect rounding at the coarser grid and record actual resampling."""
    w, h = source
    rw, rh = reference
    # Fit the longer axis on the smaller raster. Integer cross-products keep the
    # one-pixel boundary exact, including for portrait images and reverse input order.
    if abs(w*rh - h*rw) > max(w, h, rw, rh):
        raise ValueError(f"{name} aspect mismatch: {w}x{h} versus reference {rw}x{rh} "
                         "(more than one pixel after proportional scaling)")
    if source != target and notes is not None:
        record = dict(input=name, source_px=list(source), target_px=list(target), filter=method)
        if record not in notes:
            notes.append(record)
