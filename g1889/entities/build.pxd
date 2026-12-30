"""BUILD: build distance, how many tile lays apart two revenue centers are
(1889/build-distance-design.md §3).

The distance is the number of lays or upgrades, each legal in the current
phase whoever makes it, after which track joins the two; 0 is joined now.
A city whose slots are full stops every path, whoever asks. A corp's own
distance to a center is the least from its token cities (``build_from``), and
its price what the cheapest route of that many lays would cost it
(``build_prices``).
Nothing is kept in the row: each thread keeps the distances of the maps it saw
last (cache.pxd), a lay's or a token's outcome being the next state's map.
"""

from libc.stdint cimport uint8_t, uint32_t

from g1889.state cimport GameState

cpdef enum BuildLimits:
    BUILD_CAP = 5                   # the most lays counted
    BUILD_NONE = 255                # more than that, or no way to join them
    LAY_COST = 80                   # what a lay costs, if anything


cdef struct BuildMap:
    uint8_t centers[625]            # NUM_RCS x NUM_RCS: the distances
    # The rest is build.pyx's own, in its keys of lays and price
    uint8_t routes[625]             # NUM_RCS x NUM_RCS: each pair's best route
    bint has_cost                   # whether ``cost`` is filled, which waits until it is needed
    uint8_t cost[52][21]            # NUM_HEXES x NUM_PAIRS: the lays that join two endpoints inside a hex

cdef void build_distances(GameState state, BuildMap* b) noexcept nogil

# ``centers`` (NUM_RCS x NUM_RCS) for ``after``, which is ``state`` with one
# lay or token at ``hex``, given ``state``'s own map ``b``.
cdef void build_distances_after(GameState state, GameState after, int hex, BuildMap* b,
                                uint8_t* centers) noexcept nogil

# The revenue centers the corp has a token in, as a mask.
cdef uint32_t build_token_centers(GameState state, int corp) noexcept nogil
# Each center's distance (NUM_RCS) from the nearest of ``tokens``.
cdef void build_from(const uint8_t* centers, uint32_t tokens, uint8_t* out) noexcept nogil
# What the corp, whose tokens these are, would pay for its cheapest route of
# that many lays to each center (NUM_RCS), in LAY_COSTs: 0 where it has none.
cdef void build_prices(GameState state, const BuildMap* b, int corp, uint32_t tokens, uint8_t* out) noexcept nogil
