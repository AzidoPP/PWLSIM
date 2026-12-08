"""Unit-cube sample designs. Sobol direction numbers are Joe–Kuo D(6), coordinates 2–32."""
import math
import operator
import numpy as np


_DIRECTIONS = (
    (3, (1,)), (7, (1, 3)), (11, (1, 3, 1)), (13, (1, 1, 1)), (19, (1, 1, 3, 3)),
    (25, (1, 3, 5, 13)), (37, (1, 1, 5, 5, 17)), (41, (1, 1, 5, 5, 5)),
    (47, (1, 1, 7, 11, 19)), (55, (1, 1, 5, 1, 1)), (59, (1, 1, 1, 3, 11)),
    (61, (1, 3, 5, 5, 31)), (67, (1, 3, 3, 9, 7, 49)), (91, (1, 1, 1, 15, 21, 21)),
    (97, (1, 3, 1, 13, 27, 49)), (103, (1, 1, 1, 15, 7, 5)), (109, (1, 3, 1, 15, 13, 25)),
    (115, (1, 1, 5, 5, 19, 61)), (131, (1, 3, 7, 11, 23, 15, 103)),
    (137, (1, 3, 7, 13, 13, 15, 69)), (143, (1, 1, 3, 13, 7, 35, 63)),
    (145, (1, 3, 5, 9, 1, 25, 53)), (157, (1, 3, 1, 13, 9, 35, 107)),
    (167, (1, 3, 1, 5, 27, 61, 31)), (171, (1, 1, 5, 11, 19, 41, 61)),
    (185, (1, 3, 5, 3, 3, 13, 69)), (191, (1, 1, 7, 13, 1, 19, 1)),
    (193, (1, 3, 7, 5, 13, 19, 59)), (203, (1, 1, 3, 9, 25, 29, 41)),
    (211, (1, 3, 5, 13, 23, 1, 55)), (213, (1, 3, 7, 3, 13, 59, 17)),
)


def _size(n, dim):
    n, dim = operator.index(n), operator.index(dim)
    if min(n, dim) < 1:
        raise ValueError("sample count and dimension must be positive integers")
    return n, dim


def sobol(n, dim, *, seed=None, start=0):
    """Gray-code Sobol points from index start. A seed applies a 52-bit digital shift.

    The unshifted sequence starts at the origin. Use complete power-of-two prefixes
    for digital-net balance. Each integer coordinate is exactly representable as a double.
    """
    n, dim = _size(n, dim)
    start = operator.index(start)
    bits = 52
    if dim > 1 + len(_DIRECTIONS) or start < 0 or start+n > 2**bits:
        raise ValueError("Sobol supports dimensions 1..32 and indices below 2**52")
    count = max(1, (start+n-1).bit_length())
    directions = np.empty((count, dim), np.uint64)
    directions[:, 0] = [1 << (bits-1-i) for i in range(count)]
    for j, (poly, initial) in enumerate(_DIRECTIONS[:dim-1], 1):
        degree = len(initial)
        words = [m << (bits-1-i) for i, m in enumerate(initial)]
        for i in range(degree, count):
            word = words[i-degree] ^ (words[i-degree] >> degree)
            for k in range(1, degree):
                if poly & (1 << (degree-k)):
                    word ^= words[i-k]
            words.append(word)
        directions[:, j] = words[:count]
    idx = np.arange(start, start+n, dtype=np.uint64)
    gray = idx ^ (idx >> 1)
    x = np.zeros((n, dim), np.uint64)
    if seed is not None:
        x[:] = np.random.default_rng(seed).integers(1 << bits, size=dim, dtype=np.uint64)
    for i, direction in enumerate(directions):
        x[(gray & (1 << i)) != 0] ^= direction
    return x.astype(float) * 2.**-bits


def halton(n, dim, *, seed=None, start=0):
    """Radical inverses in consecutive prime bases. A seed selects a random torus shift."""
    n, dim = _size(n, dim)
    start = operator.index(start)
    if start < 0 or start+n > 2**52:
        raise ValueError("Halton indices must be in [0, 2**52)")
    primes, number = [], 2
    while len(primes) < dim:
        if all(number % p != 0 for p in primes if p <= math.isqrt(number)):
            primes.append(number)
        number += 1
    indices = np.arange(start, start+n, dtype=np.int64)
    x = np.zeros((n, dim))
    for j, prime in enumerate(primes):
        q, place = indices.copy(), 1./prime
        while np.any(q):
            q, digit = np.divmod(q, prime)
            x[:, j] += digit*place
            place /= prime
    if seed is not None:
        x = (x + np.random.default_rng(seed).random(dim)) % 1.
    return x


def latin_hypercube(n, dim, *, seed=None):
    """One randomly jittered point in every equal marginal stratum per coordinate."""
    n, dim = _size(n, dim)
    rng = np.random.default_rng(seed)
    return np.column_stack([(rng.permutation(n) + rng.random(n))/n for _ in range(dim)])


def sample_design(method, n, dim, *, seed=None):
    """Return n by dim unit coordinates. mc is independent pseudorandom sampling."""
    if method == "mc":
        return np.random.default_rng(seed).random(_size(n, dim))
    methods = {"sobol": sobol, "halton": halton, "latin": latin_hypercube}
    if method not in methods:
        raise ValueError(f"unknown sample design {method!r}")
    return methods[method](n, dim, seed=seed)


def centered_discrepancy(points):
    """Squared centred L2 discrepancy (Fang et al.), with the pair sum in blocks."""
    p = np.asarray(points, float)
    if p.ndim != 2 or min(p.shape) < 1 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("supply a nonempty matrix in the unit cube")
    n, dim = p.shape
    a = abs(p - .5)
    single = np.prod(1 + .5*a - .5*a**2, axis=1).mean()
    pairs = 0.
    block = max(1, int(np.sqrt(200_000/dim)))
    for i in range(0, n, block):
        xi, ai = p[i:i+block, None, :], a[i:i+block, None, :]
        for j in range(0, i+1, block):
            xj, aj = p[None, j:j+block, :], a[None, j:j+block, :]
            gram = 1 + .5*(ai + aj - abs(xi - xj))
            pairs += (1 if i == j else 2)*gram.prod(axis=2).sum()
    return float((13/12)**dim - 2*single + pairs/n**2)
