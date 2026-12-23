"""BUILD: build distance, how many tile lays apart two revenue centers are
(1889/build-distance-design.md §3).

The distance is the number of lays or upgrades, each legal in the current
phase whoever makes it, after which track joins the two; 0 is joined now.
A city whose slots are full stops every path, whoever asks. A corp's own
distance to a center is the least from its token cities (``build_from``).
Nothing is cached in the row: ``build_distances`` computes all of it, and
``build_distances_after`` what one lay or token changes.
"""

from libc.stdint cimport uint8_t, uint32_t

from g1889.state cimport GameState

cpdef enum BuildLimits:
    BUILD_CAP = 5                   # the most lays counted
    BUILD_NONE = 255                # more than that, or no way to join them


cdef struct BuildMap:
    uint8_t cost[52][21]            # NUM_HEXES x NUM_PAIRS: lays to join two endpoints inside a hex
    uint8_t centers[625]            # NUM_RCS x NUM_RCS: the distances

cdef void build_distances(GameState state, BuildMap* b) noexcept nogil

# ``centers`` (NUM_RCS x NUM_RCS) for ``after``, which is ``state`` with one
# lay or token at ``hex``, given ``state``'s own map ``b``.
cdef void build_distances_after(GameState state, GameState after, int hex, const BuildMap* b,
                                uint8_t* centers) noexcept nogil

# The revenue centers the corp has a token in, as a mask.
cdef uint32_t build_token_centers(GameState state, int corp) noexcept nogil
# Each center's distance (NUM_RCS) from the nearest of ``tokens``.
cdef void build_from(const uint8_t* centers, uint32_t tokens, uint8_t* out) noexcept nogil
