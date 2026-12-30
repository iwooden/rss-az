"""Build distance in plain Python (1889/build-distance-design.md §3), which
``g1889/entities/build.pyx`` must equal: the costs of joining two endpoints of
a hex, sides 0-5 and the center 6, and one search from each revenue center. A
cost is ``(lays, price)``, the price in ¥, and the least comes first by lays."""

import collections

import g1889.data.tables as D
from g1889.entities.hexmap import MAP
from g1889.entities.phase import PHASE
from g1889.entities.private import PRIVATES

CAP = 5
NONE = 255
NODE = 6
PAIR = {}
for _p in range(D.NUM_PAIRS):
    PAIR[D.PAIR_A[_p], D.PAIR_B[_p]] = PAIR[D.PAIR_B[_p], D.PAIR_A[_p]] = _p


def _joined(tile, rotation, tokens):
    """The endpoint pairs a tile joins; a city or town joins its sides, unless
    the city's slots are full."""
    mask = D.TILE_MASK[tile][rotation]
    pairs = {(a, b) for (a, b), p in PAIR.items() if mask >> p & 1}
    passable = D.TILE_RC[tile] == D.RC_TOWN or D.TILE_RC[tile] == D.RC_CITY and tokens < D.TILE_SLOTS[tile]
    sides = [a for a, b in pairs if b == NODE] if passable else []
    return pairs | {(a, b) for a in sides for b in sides if a != b}


def lays_on(state, h, tile, rotation):
    """The upgrades of a tile that some corp could lay on the hex now."""
    if any(D.HEX_BLOCKER[h] == p and PRIVATES[p].blocks_hex(state, h) for p in range(D.NUM_PRIVATES)):
        return []
    k = tile * D.NUM_SIDES + rotation
    colors = D.PHASE_TILE_COLORS[PHASE.current(state)]
    upgrades = [(D.UPG_TILE[i], D.UPG_ROT[i]) for i in range(D.UPG_START[k], D.UPG_START[k + 1])]
    return [(t, r) for t, r in upgrades
            if colors >> D.TILE_COLOR[t] & 1 and MAP.supply(state, t) > 0 and not D.TILE_BLOCKS_LAY[t]
            and not D.TILE_EXITS[t][r] & ~D.HEX_EXIT_MASK[h]]


def lay_price(tile, smr):
    """What a lay that replaces the tile costs, for SMR's owner or not."""
    free = smr and D.TILE_TERRAIN[tile] == D.TERRAIN_MOUNTAIN
    return D.TILE_COST[tile] - (min(D.SMR_DISCOUNT, D.TILE_COST[tile]) if free else 0)


def lays_joining(state, h, smr=False):
    """{(a, b): (lays, price, [the tiles laid])}, of 0, 1, or 2 lays."""
    tokens = bin(MAP.tokens(state, h)).count('1')
    best, tiles = {}, [(0, [(MAP.tile(state, h), MAP.rotation(state, h))])]
    for lays in range(3):
        for paid, laid in tiles:
            tile, rotation = laid[-1]
            for pair in _joined(tile, rotation, tokens):
                if pair not in best or (lays, paid) < best[pair][:2]:
                    best[pair] = lays, paid, laid[1:]
        tiles = [(paid + lay_price(laid[-1][0], smr), [*laid, after])
                 for paid, laid in tiles for after in lays_on(state, h, *laid[-1])]
    return best


def _across(h, side):
    """The hex and side that ``h``'s open side faces, or None."""
    other, back = D.HEX_NEIGHBOR[h][side], (side + 3) % D.NUM_SIDES
    if other >= 0 and D.HEX_EXIT_MASK[h] >> side & 1 and D.HEX_EXIT_MASK[other] >> back & 1:
        return other, back
    return None


def _search(costs, source):
    """{center: (lays, price, route)} from ``source``, the route as the (hex,
    a, b) it crosses. Each (hex, side) entered keeps the first path to reach it
    at its cost, and the edges and centers that path has used; a step that would
    use one again is dropped."""
    start = D.RC_HEX[source]
    best, used, found = {}, {}, {source: (0, 0, [])}
    queues = collections.defaultdict(collections.deque)

    def reach(entry, cost, path, points):
        best[entry], used[entry] = cost, (path, points)
        queues[cost].append(entry)

    for side in range(D.NUM_SIDES):
        entry, cost = _across(start, side), costs[start].get((side, NODE))
        if entry and cost:
            reach(entry, cost, [(start, side, NODE)], {start, frozenset([(start, side), entry])})
    while queues:
        now = min(queues)
        while queues[now]:
            entry = queues[now].popleft()
            h, side = entry
            path, points = used[entry]
            if best[entry] != now or h in points:
                continue
            for to in range(7):
                cost = costs[h].get((side, to))
                after = cost and (now[0] + cost[0], now[1] + cost[1])
                if after is None or after[0] > CAP:
                    continue
                route = [*path, (h, side, to)]
                if to == NODE:
                    center = D.HEX_RC[h]
                    if center not in found or after < found[center][:2]:
                        found[center] = *after, route
                    continue
                there = _across(h, to)
                if there is None or there in best and after >= best[there]:
                    continue
                edge = frozenset([(h, to), there])
                if edge not in points:
                    reach(there, after, route, points | {edge} | ({h} if D.HEX_RC[h] >= 0 else set()))
        del queues[now]
    return found


def build_routes(state, smr=False):
    """{(a, b): (lays, price, route)} of the 25 centers, the better direction's,
    for SMR's owner or not."""
    joining = [lays_joining(state, h, smr) for h in range(D.NUM_HEXES)]
    costs = [{pair: (lays, price) for pair, (lays, price, _) in of_hex.items()} for of_hex in joining]
    found = [_search(costs, r) for r in range(D.NUM_RCS)]
    return {(a, b): min((found[x][y] for x, y in ((a, b), (b, a)) if y in found[x]), key=lambda route: route[:2])
            for a in range(D.NUM_RCS) for b in range(D.NUM_RCS) if b in found[a] or a in found[b]}


def distances_of(routes):
    """The 25 x 25 distances; NONE for none within CAP lays."""
    return [[routes[a, b][0] if (a, b) in routes else NONE for b in range(D.NUM_RCS)] for a in range(D.NUM_RCS)]


def build_distances(state):
    return distances_of(build_routes(state))


def corp_tokens(state, corp):
    return [r for r in range(D.NUM_RCS) if MAP.tokens(state, D.RC_HEX[r]) >> corp & 1]


def corp_distances(state, centers, corp):
    """A corp's distance to each center, from its nearest token."""
    return [min([int(centers[t][r]) for t in corp_tokens(state, corp)], default=NONE) for r in range(D.NUM_RCS)]


def corp_routes(state, corp, routes, smr_routes=None):
    """{center: (lays, price, route)}: a corp's cheapest shortest route to each
    center. With ``smr_routes`` it owns SMR, whose discount changes no distance."""
    out = {}
    for r in range(D.NUM_RCS):
        ways = [routes[t, r] for t in corp_tokens(state, corp) if (t, r) in routes]
        if ways:
            lays = min(way[0] for way in ways)
            ways += [smr_routes[t, r] for t in corp_tokens(state, corp) if (t, r) in smr_routes] if smr_routes else []
            out[r] = min((way for way in ways if way[0] == lays), key=lambda way: way[1])
    return out
