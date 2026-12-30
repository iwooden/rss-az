"""OFFERS; see offers.pxd."""

from libc.stdint cimport int16_t, uint64_t
from libc.string cimport memcpy, memset

from g1889.actions cimport LayCandidate, lay_follows_rule, loose_lay_candidates
from g1889.cache cimport CACHE_OFFERS, cache_value, mixed
from g1889.constants cimport OWNER_CORP
from g1889.data.tables cimport (
    MAX_LAY_CANDIDATES, NUM_CORPS, NUM_HEXES, NUM_SUPPLY_TILES, NUM_TRACK_HEXES, NUM_TRAIN_TYPES,
    PRIVATE_SMR, SMR_DISCOUNT, TILE_COST,
)
from g1889.entities.corp cimport corp_cash, corp_floated, corp_president
from g1889.entities.graph cimport graph_node, graph_sides
from g1889.entities.hexmap cimport MapKey, map_key, map_lay_cost, map_put_tile
from g1889.entities.phase cimport game_phase, phase_on_train_bought
from g1889.entities.private cimport private_owner
from g1889.entities.trains cimport corp_train_count, corp_train_total, trains_cheapest_type, trains_limit, trains_set_count
from g1889.entities.turn cimport turn_num_players
from g1889.routes.solver cimport (
    ILLEGAL, MAX_LAYS, Lay, LayMap, LayRule, LayRun, lay_map, routes_refresh_hypotheticals, solve_lays,
    trim_trains_to_limit,
)
from g1889.state cimport CORP_FIELDS, LAYOUT, GameState, copy_row


cdef struct _Key:                   # what a corp's offer depends on
    MapKey map
    uint64_t corp                   # _corp_key


cdef int LAY_COST = max(TILE_COST[t] for t in range(<int>NUM_SUPPLY_TILES + <int>NUM_HEXES))


cdef uint64_t _corp_key(GameState state, int corp, int next_type) noexcept nogil:
    """What the corp's offer depends on besides the map; ``next_type`` is
    -1 without room for one more train. Of its cash, that is whether it can pay
    for a lay that costs."""
    cdef uint64_t key = corp
    cdef int i
    key = key << 3 | game_phase(state)
    key = key << 3 | (next_type + 1)
    for i in range(<int>NUM_TRAIN_TYPES):
        key = key << 3 | corp_train_count(state, corp, i)
    key = key << 1 | (corp_cash(state, corp) >= LAY_COST)
    key = key << 1 | (private_owner(state, PRIVATE_SMR) == <int>OWNER_CORP + corp)
    return key


cdef inline int _next_type(GameState state, int corp) noexcept nogil:
    """The next train while the corp has room for it, as in ``route_with_next``."""
    return trains_cheapest_type(state) if corp_train_total(state, corp) < trains_limit(state) else -1


cdef int _runs(GameState state, GameState scratch, int corp, LayRun* runs) noexcept nogil:
    """The corp's trains with the next one, if it has room, then now; how many."""
    cdef int next_type = _next_type(state, corp)
    cdef int fields = LAYOUT.corps_offset + corp * CORP_FIELDS.size
    cdef int num_runs = 1 + (next_type >= 0)
    cdef LayRun* now = &runs[num_runs - 1]
    cdef int t
    for t in range(<int>NUM_TRAIN_TYPES):
        now.counts[t] = corp_train_count(state, corp, t)
    now.phase = game_phase(state)
    now.revenue = state._data[fields + CORP_FIELDS.route_cache]
    if next_type < 0:
        return 1
    copy_row(scratch, state)
    trains_set_count(scratch, corp, next_type, now.counts[next_type] + 1)
    if phase_on_train_bought(scratch, next_type):
        trim_trains_to_limit(scratch, corp)
    for t in range(<int>NUM_TRAIN_TYPES):
        runs[0].counts[t] = corp_train_count(scratch, corp, t)
    runs[0].phase = game_phase(scratch)
    runs[0].revenue = state._data[fields + CORP_FIELDS.route_with_next]
    return 2


cdef void _gains(GameState state, GameState scratch, const LayMap* m, int corp, Lay* lays, int count,
                 LayRule rule) noexcept nogil:
    cdef LayRun runs[2]
    cdef int num_runs = _runs(state, scratch, corp, runs)
    cdef int i
    solve_lays(state, scratch, m, corp, runs, num_runs, lays, count, rule)
    if num_runs == 1:
        for i in range(count):
            lays[i].gain[NOW] = lays[i].gain[NEXT]


cdef void lay_gains(GameState state, GameState scratch, const LayMap* m, int corp, Lay* lays,
                    int count) noexcept nogil:
    _gains(state, scratch, m, corp, lays, count, NULL)


cdef void others_lay_gains(GameState state, GameState scratch, const LayMap* m, int corp, int player,
                           const Lay* lays, int count, int16_t (*gains)[4]) noexcept nogil:
    cdef Lay tried[675]             # MAX_LAYS
    cdef int c, i, first
    memset(gains, 0, count * sizeof(gains[0]))
    for c in range(<int>NUM_CORPS):
        if c == corp or not corp_floated(state, c):
            continue
        memcpy(tried, lays, count * sizeof(Lay))
        lay_gains(state, scratch, m, c, tried, count)
        first = 2 if corp_president(state, c) == player else 0
        for i in range(count):
            gains[i][first + NEXT] += <int16_t>tried[i].gain[NEXT]
            gains[i][first + NOW] += <int16_t>tried[i].gain[NOW]


cdef int _new_centers(GameState state, GameState scratch, int corp, const Lay* lay) noexcept nogil:
    cdef int h
    cdef int gained = 0
    copy_row(scratch, state)
    map_put_tile(scratch, lay.hex, lay.tile, lay.rotation, 1 << corp)
    for h in range(<int>NUM_HEXES):
        gained += graph_node(scratch, corp, h) - graph_node(state, corp, h)
    return gained


cdef Offer _find_offer(GameState state, GameState scratch, const LayMap* m, int corp) noexcept nogil:
    """The corp's offer. The semi-restrictive rule's walks and the centers are
    found only for lays that they could decide between."""
    cdef LayCandidate candidates[15]  # MAX_LAY_CANDIDATES
    cdef Lay lays[675]              # MAX_LAYS
    cdef int16_t cost[675]
    cdef int16_t centers[675]       # -1 until found
    cdef Offer offer
    cdef int count = 0
    cdef int h, i, n, price, best
    cdef bint mixed
    for h in range(<int>NUM_HEXES):
        price = map_lay_cost(state, h, corp)
        n = loose_lay_candidates(state, corp, h, candidates) if price <= corp_cash(state, corp) else 0
        for i in range(n):
            lays[count].hex = h
            lays[count].tile, lays[count].rotation = candidates[i].tile, candidates[i].rotation
            cost[count] = <int16_t>price
            centers[count] = -1
            count += 1
    _gains(state, scratch, m, corp, lays, count, lay_follows_rule)
    while True:
        best = -1
        mixed = False               # lays with the best gains differ in cost, so the centers matter
        for i in range(count):
            if lays[i].gain[NEXT] < 0 or best >= 0 and _compare(&lays[i], &lays[best]) < 0:
                continue
            if best < 0 or _compare(&lays[i], &lays[best]) > 0:
                best = i
                mixed = False
            mixed = mixed or cost[i] != cost[best]
        if best < 0:
            memset(&offer, 0, sizeof(offer))
            return offer
        for i in range(best, count if mixed else 0):
            if lays[i].gain[NEXT] < 0 or _compare(&lays[i], &lays[best]) != 0:
                continue
            if centers[i] < 0:
                centers[i] = <int16_t>_new_centers(state, scratch, corp, &lays[i]) if lays[i].reaches else 0
            if centers[i] > centers[best] or centers[i] == centers[best] and cost[i] < cost[best]:
                best = i
        if lays[best].legal or lay_follows_rule(state, corp, lays[best].hex, lays[best].tile, lays[best].rotation):
            offer.legal = 1
            offer.now, offer.next = <int16_t>lays[best].gain[NOW], <int16_t>lays[best].gain[NEXT]
            offer.cost = cost[best]
            return offer
        lays[best].gain[NEXT] = ILLEGAL


cdef inline int _compare(const Lay* a, const Lay* b) noexcept nogil:
    return a.gain[NEXT] - b.gain[NEXT] if a.gain[NEXT] != b.gain[NEXT] else a.gain[NOW] - b.gain[NOW]


cdef void corp_offers(GameState state, GameState scratch, Offer* out) noexcept nogil:
    _corp_offers(state, scratch, out, True)


cdef void _corp_offers(GameState state, GameState scratch, Offer* out, bint cached) noexcept nogil:
    cdef _Key key
    cdef LayMap segments
    cdef Offer* offer
    cdef uint64_t map_hash = map_key(state, &key.map)
    cdef int c
    cdef bint loaded = False
    cdef bint found = False
    memset(out, 0, <int>NUM_CORPS * sizeof(Offer))
    for c in range(<int>NUM_CORPS):
        if not corp_floated(state, c):
            continue
        offer = &out[c]
        if cached:
            key.corp = _corp_key(state, c, _next_type(state, c))
            offer = <Offer*>cache_value(CACHE_OFFERS, mixed(map_hash ^ key.corp), &key, sizeof(_Key), sizeof(Offer),
                                        &found)
        if not found:
            if not loaded:
                lay_map(state, &segments)
                loaded = True
            offer[0] = _find_offer(state, scratch, &segments, c)
        out[c] = offer[0]


cpdef list corp_offers_py(GameState state, bint cached=True):
    """``(legal, now, next, cost)`` of every corp, for tests: from the cache or
    without it."""
    cdef Offer offers[7]            # NUM_CORPS
    cdef int c
    cdef GameState scratch = GameState.from_array(state._array, turn_num_players(state), state.max_players)
    for c in range(<int>NUM_CORPS):
        routes_refresh_hypotheticals(state, scratch, c)
    _corp_offers(state, scratch, offers, cached)
    return [(offers[c].legal != 0, offers[c].now, offers[c].next, offers[c].cost) for c in range(<int>NUM_CORPS)]


# The arrays and keys are sized with literals, and a lay is free or costs LAY_COST.
assert <int>MAX_LAYS == <int>NUM_TRACK_HEXES * <int>MAX_LAY_CANDIDATES == 675
assert <int>NUM_CORPS <= 7 and <int>NUM_TRAIN_TYPES == 6
assert all(TILE_COST[t] in (0, LAY_COST) for t in range(<int>NUM_SUPPLY_TILES + <int>NUM_HEXES))
assert <int>SMR_DISCOUNT >= LAY_COST
