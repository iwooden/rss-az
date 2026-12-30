"""BUILD; see build.pxd and 1889/build-distance-design.md §3.

**Keys.** A route is its number of lays and what they cost, as one integer:
``LAY`` for each lay and 1 for each ``LAY_COST`` (¥80; no lay costs anything
else). The least key is the fewest lays, and among those the cheapest.

**Costs.** A hex has six sides and, if it is a revenue center, a center
(``NODE``). For each pair of these, the cost is the least key of the lays on
the hex, 0, 1, or 2 of them, after which the two are joined inside it, or none.
Each lay is charged from the tile it replaces. Side to side through the center
counts where a train may pass it: not at an offboard, nor in a city whose
tokens fill the slots of the tile then there.

**The search.** One from each revenue center, over states "about to enter hex
h at side s", in order of their keys, with a first-in-first-out queue for each.
Each state keeps the hex edges and centers on the first path to reach it, and a
step that would use one again is dropped, so a path cannot turn round in a loop
and come back on its own track. Keeping one path a state makes this a heuristic
for the shortest simple path (§3.4 has how good); the two directions of a pair
can differ, and the smaller stands.

**SMR's owner** pays nothing on pure mountains, so its cheapest routes are
found by the same searches on its own costs. Its distances stay everyone's.
"""

from libc.stdint cimport int8_t, int16_t, uint8_t, uint32_t, uint64_t
from libc.string cimport memcmp, memcpy, memset

import numpy as np

from g1889.cache cimport CACHE_BUILD, cache_value, mixed
from g1889.constants cimport OWNER_CORP
from g1889.data.tables cimport (
    HEX_EXIT_MASK, HEX_NEIGHBOR, HEX_RC, NODE, NUM_HEXES, NUM_PAIRS, NUM_RCS, NUM_SIDES, NUM_SUPPLY_TILES, NUM_TILES,
    PAIR_A, PAIR_B, PHASE_TILE_COLORS, PRIVATE_SMR, RC_CITY, RC_HEX, RC_TOWN, TILE_BLOCKS_LAY, TILE_COLOR, TILE_EXITS,
    TILE_MASK, TILE_RC, TILE_SLOTS, UPG_ROT, UPG_START, UPG_TILE,
)
from g1889.entities.hexmap cimport (
    MapKey, hex_rotation, hex_tile, hex_tokens, map_key, map_token_count, supply_count, tile_lay_cost,
)
from g1889.entities.phase cimport game_phase
from g1889.entities.private cimport private_blocks_hex, private_owner
from g1889.state cimport GameState

cdef extern from *:
    int __builtin_ctzll(unsigned long long) nogil


cdef enum:
    NUM_ENTRIES = 312               # NUM_HEXES * NUM_SIDES: hex h at side s is h * NUM_SIDES + s
    LAY = 8                         # a lay in a key; at most one LAY_COST each, so BUILD_CAP of them fit under it
    NUM_KEYS = 48                   # (BUILD_CAP + 1) * LAY
    CACHED_SIZE = 632               # a map's keys, NUM_RCS * NUM_RCS, in the cache: a multiple of 8


# =============================================================================
# STATIC TABLES
# =============================================================================

cdef uint32_t THROUGH[92][6]        # TILE_MASK, and the sides joined through a center that can be passed

# A step out of a hex entered at a side: the pair it crosses, and where it
# leads, an entry or NUM_ENTRIES + a center. ``edge`` is the hex edge it
# crosses, one id for its two sides (116 of them), or -1 into a center.
cdef struct _Step:
    int16_t target
    int8_t pair
    int8_t edge

cdef _Step STEPS[312][6]            # NUM_ENTRIES
cdef uint8_t NUM_STEPS[312]
cdef _Step STARTS[25][6]            # NUM_RCS: out of the center itself
cdef uint8_t NUM_STARTS[25]


def _init_tables():
    pair_of = {}
    for p in range(<int>NUM_PAIRS):
        pair_of[PAIR_A[p], PAIR_B[p]] = pair_of[PAIR_B[p], PAIR_A[p]] = p
    for tile in range(<int>NUM_TILES):
        for rotation in range(<int>NUM_SIDES):
            mask = TILE_MASK[tile][rotation]
            if TILE_RC[tile] == <int>RC_CITY or TILE_RC[tile] == <int>RC_TOWN:
                sides = [s for s in range(<int>NUM_SIDES) if mask >> pair_of[s, <int>NODE] & 1]
                for a in sides:
                    for b in sides:
                        if a < b:
                            mask |= 1 << pair_of[a, b]
            THROUGH[tile][rotation] = mask

    # An edge can be crossed where both its hexes leave the side open.
    edges = {}
    for hex_ in range(<int>NUM_HEXES):
        for side in range(<int>NUM_SIDES):
            across = HEX_NEIGHBOR[hex_][side]
            back = (side + 3) % <int>NUM_SIDES
            if across >= 0 and HEX_EXIT_MASK[hex_] >> side & 1 and HEX_EXIT_MASK[across] >> back & 1:
                edges[hex_, side] = edges.get((across, back), len(set(edges.values())))
    assert len(set(edges.values())) < 128

    def step(int hex_, int side, int to):
        cdef _Step out
        out.pair = pair_of[side, to]
        out.edge = -1 if to == <int>NODE else edges[hex_, to]
        out.target = (<int>NUM_ENTRIES + HEX_RC[hex_] if to == <int>NODE
                      else HEX_NEIGHBOR[hex_][to] * <int>NUM_SIDES + (to + 3) % <int>NUM_SIDES)
        return out

    for hex_ in range(<int>NUM_HEXES):
        ways = [s for s in range(<int>NUM_SIDES) if (hex_, s) in edges]
        for side in range(<int>NUM_SIDES):
            steps = [step(hex_, side, to) for to in ways if to != side]
            if HEX_RC[hex_] >= 0:
                steps.append(step(hex_, side, <int>NODE))
            entry = hex_ * <int>NUM_SIDES + side
            NUM_STEPS[entry] = len(steps)
            for i, s in enumerate(steps):
                STEPS[entry][i] = s
        if HEX_RC[hex_] >= 0:
            NUM_STARTS[HEX_RC[hex_]] = len(ways)
            for i, side in enumerate(ways):
                STARTS[HEX_RC[hex_]][i] = step(hex_, <int>NODE, side)


_init_tables()


# =============================================================================
# COSTS
# =============================================================================

cdef inline uint32_t _joined(int tile, int rotation, int tokens) noexcept nogil:
    """The endpoint pairs the tile joins, holding ``tokens`` tokens."""
    if TILE_RC[tile] == <int>RC_CITY and tokens >= TILE_SLOTS[tile]:
        return TILE_MASK[tile][rotation]
    return THROUGH[tile][rotation]


cdef inline bint _can_lay(GameState state, int hex, int tile, int rotation, int colors) noexcept nogil:
    """An upgrade legal for some corp: ``_lay_scan`` (actions.pyx) without the
    corp's reach, its cash, and the privates' own lays."""
    return (colors >> TILE_COLOR[tile] & 1 and supply_count(state, tile) > 0 and not TILE_BLOCKS_LAY[tile]
            and not (TILE_EXITS[tile][rotation] & ~HEX_EXIT_MASK[hex]))


cdef inline int _price(int tile, bint smr) noexcept nogil:
    """What a lay on the tile adds to a key besides LAY."""
    return tile_lay_cost(tile, smr) > 0


cdef void _hex_costs(GameState state, int hex, int colors, bint smr, uint8_t* cost) noexcept nogil:
    """The hex's 21 pair costs, for SMR's owner or not. A third lay on one hex
    is not counted."""
    cdef int tile = hex_tile(state, hex)
    cdef int rotation = hex_rotation(state, hex)
    cdef int tokens = map_token_count(state, hex)
    cdef int k = tile * <int>NUM_SIDES + rotation
    cdef uint32_t now = _joined(tile, rotation, tokens)
    cdef uint32_t one = now
    cdef uint32_t two[2]            # by the second lay's price
    cdef int price = _price(tile, smr)
    cdef int i, j, p, laid
    two[0] = two[1] = 0
    if not private_blocks_hex(state, hex):
        for i in range(UPG_START[k], UPG_START[k + 1]):
            tile, rotation = UPG_TILE[i], UPG_ROT[i]
            if not _can_lay(state, hex, tile, rotation, colors):
                continue
            one |= _joined(tile, rotation, tokens)
            if not (colors >> (TILE_COLOR[tile] + 1)):
                continue                # the phase has no later color
            laid = tile * <int>NUM_SIDES + rotation
            for j in range(UPG_START[laid], UPG_START[laid + 1]):
                if _can_lay(state, hex, UPG_TILE[j], UPG_ROT[j], colors):
                    two[_price(tile, smr)] |= _joined(UPG_TILE[j], UPG_ROT[j], tokens)
    for p in range(<int>NUM_PAIRS):
        cost[p] = (0 if now >> p & 1 else <int>LAY + price if one >> p & 1
                   else 2 * <int>LAY + price if two[0] >> p & 1
                   else 2 * <int>LAY + price + 1 if two[1] >> p & 1 else <int>BUILD_NONE)


# =============================================================================
# THE SEARCH
# =============================================================================

cdef struct _Used:                  # the edges and centers on a path
    uint64_t edges[2]
    uint64_t centers


cdef void _search(const uint8_t (*cost)[21], int source, uint8_t* found) noexcept nogil:
    """The least key from center ``source`` to each center, up to BUILD_CAP lays."""
    cdef uint8_t entered[312]       # NUM_ENTRIES: and to each entry
    cdef int16_t queue[48][312]     # NUM_KEYS: a queue holds one key's entries, each once
    cdef int tail[48]
    cdef uint64_t waiting = 0       # the queues with entries left, a bit each
    cdef _Used used[312]            # NUM_ENTRIES
    cdef const _Used* path
    cdef const uint8_t* row
    cdef const _Step* step
    cdef int hex = RC_HEX[source]
    cdef int d, i, k, n, entry, there
    cdef uint64_t here
    memset(entered, <int>BUILD_NONE, <int>NUM_ENTRIES)
    memset(found, <int>BUILD_NONE, <int>NUM_RCS)
    memset(tail, 0, sizeof(tail))
    found[source] = 0
    row = cost[hex]
    for i in range(NUM_STARTS[source]):
        step = &STARTS[source][i]
        d = row[step.pair]
        if d >= <int>NUM_KEYS:
            continue
        entered[step.target] = <uint8_t>d
        used[step.target].edges[0] = used[step.target].edges[1] = 0
        used[step.target].edges[step.edge >> 6] = (<uint64_t>1) << (step.edge & 63)
        used[step.target].centers = (<uint64_t>1) << hex
        queue[d][tail[d]] = step.target
        tail[d] += 1
        waiting |= (<uint64_t>1) << d
    while waiting:
        d = __builtin_ctzll(waiting)
        k = 0
        while k < tail[d]:          # steps of cost 0 add to it
            entry = queue[d][k]
            k += 1
            if entered[entry] != d:
                continue            # reached by a better route since
            hex = entry // <int>NUM_SIDES
            path = &used[entry]
            here = (<uint64_t>1) << hex if HEX_RC[hex] >= 0 else 0
            if path.centers & here:
                continue
            row = cost[hex]
            for i in range(NUM_STEPS[entry]):
                step = &STEPS[entry][i]
                n = d + row[step.pair]
                if n >= <int>NUM_KEYS:
                    continue
                there = step.target
                if there >= <int>NUM_ENTRIES:
                    if n < found[there - <int>NUM_ENTRIES]:
                        found[there - <int>NUM_ENTRIES] = <uint8_t>n
                    continue
                if n >= entered[there] or path.edges[step.edge >> 6] >> (step.edge & 63) & 1:
                    continue
                entered[there] = <uint8_t>n
                used[there] = path[0]
                used[there].edges[step.edge >> 6] |= (<uint64_t>1) << (step.edge & 63)
                used[there].centers |= here
                queue[n][tail[n]] = <int16_t>there
                tail[n] += 1
                waiting |= (<uint64_t>1) << n
        waiting &= waiting - 1


cdef void _search_all(const uint8_t (*cost)[21], uint8_t* routes) noexcept nogil:
    """Each pair's key, the smaller of its two directions."""
    cdef uint8_t found[25][25]      # NUM_RCS
    cdef int a, b
    for a in range(<int>NUM_RCS):
        _search(cost, a, found[a])
    for a in range(<int>NUM_RCS):
        for b in range(<int>NUM_RCS):
            routes[a * <int>NUM_RCS + b] = min(found[a][b], found[b][a])


cdef struct _Key:                   # what the distances depend on
    MapKey map
    uint64_t colors                 # that the phase allows, and whether for SMR's owner


cdef uint8_t* _cached(GameState state, bint smr, bint* found) noexcept nogil:
    """Where the thread keeps the state's keys, and whether they are there yet."""
    cdef _Key key
    cdef uint64_t hash_ = map_key(state, &key.map)
    key.colors = PHASE_TILE_COLORS[game_phase(state)] | smr << 8
    return <uint8_t*>cache_value(CACHE_BUILD, mixed(hash_ ^ key.colors), &key, sizeof(_Key), CACHED_SIZE, found)


cdef void _fill_cost(GameState state, bint smr, uint8_t (*cost)[21]) noexcept nogil:
    cdef int hex
    for hex in range(<int>NUM_HEXES):
        _hex_costs(state, hex, PHASE_TILE_COLORS[game_phase(state)], smr, cost[hex])


cdef inline void _lays(const uint8_t* routes, uint8_t* centers) noexcept nogil:
    cdef int i
    for i in range(<int>NUM_RCS * <int>NUM_RCS):
        centers[i] = routes[i] // <int>LAY if routes[i] < <int>NUM_KEYS else <int>BUILD_NONE


cdef void build_distances(GameState state, BuildMap* b) noexcept nogil:
    cdef bint found
    cdef uint8_t* cached = _cached(state, False, &found)
    b.has_cost = not found
    if not found:
        _fill_cost(state, False, b.cost)
        _search_all(b.cost, cached)
    memcpy(b.routes, cached, sizeof(b.routes))
    _lays(b.routes, b.centers)


cdef void build_distances_after(GameState state, GameState after, int hex, BuildMap* b,
                                uint8_t* centers) noexcept nogil:
    cdef bint found
    cdef uint8_t* cached = _cached(after, False, &found)
    if not found:
        _search_after(state, after, hex, b, cached)
    _lays(cached, centers)


cdef void _search_after(GameState state, GameState after, int hex, BuildMap* b, uint8_t* routes) noexcept nogil:
    """A lay changes its own hex's costs, and others' where it takes a tile's
    last copy or returns one; a token changes them only where it fills the
    city. If any changed, nearly every search does, so all are run again."""
    cdef uint8_t cost[52][21]       # NUM_HEXES, NUM_PAIRS
    cdef int colors = PHASE_TILE_COLORS[game_phase(after)]
    cdef int first = hex, last = hex
    cdef int h, i
    if not b.has_cost:
        _fill_cost(state, False, b.cost)
        b.has_cost = True
    for i in range(<int>NUM_SUPPLY_TILES):
        if (supply_count(state, i) > 0) != (supply_count(after, i) > 0):
            first, last = 0, <int>NUM_HEXES - 1
            break
    memcpy(cost, b.cost, sizeof(cost))
    for h in range(first, last + 1):
        _hex_costs(after, h, colors, False, cost[h])
    if memcmp(cost, b.cost, sizeof(cost)):
        _search_all(cost, routes)
    else:
        memcpy(routes, b.routes, sizeof(b.routes))


# =============================================================================
# A CORP'S DISTANCES
# =============================================================================

cdef uint32_t build_token_centers(GameState state, int corp) noexcept nogil:
    cdef uint32_t mask = 0
    cdef int r
    for r in range(<int>NUM_RCS):
        mask |= <uint32_t>(hex_tokens(state, RC_HEX[r]) >> corp & 1) << r
    return mask


cdef void build_from(const uint8_t* centers, uint32_t tokens, uint8_t* out) noexcept nogil:
    cdef int r, i
    memset(out, <int>BUILD_NONE, <int>NUM_RCS)
    for r in range(<int>NUM_RCS):
        if tokens >> r & 1:
            for i in range(<int>NUM_RCS):
                out[i] = min(out[i], centers[r * <int>NUM_RCS + i])


cdef void build_prices(GameState state, const BuildMap* b, int corp, uint32_t tokens, uint8_t* out) noexcept nogil:
    cdef uint8_t cost[52][21]       # NUM_HEXES x NUM_PAIRS
    cdef uint8_t owners[25]         # NUM_RCS: SMR's owner's keys
    cdef uint8_t* cached
    cdef int r
    cdef bint found
    cdef bint smr = private_owner(state, PRIVATE_SMR) == <int>OWNER_CORP + corp
    build_from(b.routes, tokens, out)
    if smr:
        cached = _cached(state, True, &found)
        if not found:
            _fill_cost(state, True, cost)
            _search_all(cost, cached)
        build_from(cached, tokens, owners)
    for r in range(<int>NUM_RCS):
        if smr and owners[r] // <int>LAY == out[r] // <int>LAY:
            out[r] = min(out[r], owners[r])
        out[r] = out[r] % <int>LAY if out[r] < <int>NUM_KEYS else 0


# =============================================================================
# PYTHON
# =============================================================================

def build_distances_py(GameState state, bint cached=True):
    """``(NUM_RCS, NUM_RCS)`` uint8: the build distances, BUILD_NONE for none
    within BUILD_CAP; from the cache, or, for tests, without it."""
    cdef BuildMap b
    cdef uint8_t[:, ::1] view
    out = np.empty((<int>NUM_RCS, <int>NUM_RCS), np.uint8)
    view = out
    if cached:
        build_distances(state, &b)
    else:
        _fill_cost(state, False, b.cost)
        _search_all(b.cost, b.routes)
    _lays(b.routes, &view[0, 0])
    return out


def build_prices_py(GameState state, int corp):
    """``(NUM_RCS,)`` ints: what the corp pays for its cheapest shortest route to each center, in ¥."""
    cdef BuildMap b
    cdef uint8_t[25] prices         # NUM_RCS
    build_distances(state, &b)
    build_prices(state, &b, corp, build_token_centers(state, corp), prices)
    return [prices[r] * <int>LAY_COST for r in range(<int>NUM_RCS)]


def build_distances_after_py(GameState state, GameState after, int hex, bint cached=True):
    """The same for ``after``, ``state`` with one lay or token at ``hex``, by
    ``build_distances_after``."""
    cdef BuildMap b
    cdef uint8_t[625] routes        # NUM_RCS x NUM_RCS
    cdef uint8_t[:, ::1] view
    out = np.empty((<int>NUM_RCS, <int>NUM_RCS), np.uint8)
    view = out
    build_distances(state, &b)
    if cached:
        build_distances_after(state, after, hex, &b, &view[0, 0])
    else:
        _search_after(state, after, hex, &b, routes)
        _lays(routes, &view[0, 0])
    return out


assert NUM_ENTRIES == NUM_HEXES * NUM_SIDES and NUM_RCS == 25 and NUM_PAIRS == 21 and NODE == NUM_SIDES
assert 0 <= CACHED_SIZE - NUM_RCS * NUM_RCS < 8 and NUM_KEYS == (<int>BUILD_CAP + 1) * LAY and <int>BUILD_CAP < LAY
assert all(tile_lay_cost(t, smr) in (0, <int>LAY_COST) for t in range(<int>NUM_TILES) for smr in (False, True))
