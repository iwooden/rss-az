"""Build distance in plain Python (1889/build-distance-design.md §3), which
``g1889/entities/build.pyx`` must equal: the costs of joining two endpoints of
a hex, sides 0-5 and the center 6, and one search from each revenue center."""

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


def hex_costs(state, h):
    """{(a, b): lays}: 0, 1, or 2."""
    tokens = bin(MAP.tokens(state, h)).count('1')
    costs, tiles = {}, {(MAP.tile(state, h), MAP.rotation(state, h))}
    for lays in range(3):
        for tile, rotation in tiles:
            for pair in _joined(tile, rotation, tokens):
                costs.setdefault(pair, lays)
        tiles = {after for tile, rotation in tiles for after in lays_on(state, h, tile, rotation)}
    return costs


def _across(h, side):
    """The hex and side that ``h``'s open side faces, or None."""
    other, back = D.HEX_NEIGHBOR[h][side], (side + 3) % D.NUM_SIDES
    if other >= 0 and D.HEX_EXIT_MASK[h] >> side & 1 and D.HEX_EXIT_MASK[other] >> back & 1:
        return other, back
    return None


def _search(costs, source):
    """Each center's distance from ``source``. Each (hex, side) entered keeps
    the first path to reach it at its distance, as the edges and centers it has
    used; a step that would use one again is dropped."""
    start = D.RC_HEX[source]
    best, used, found = {}, {}, {source: 0}
    queues = collections.defaultdict(collections.deque)
    for side in range(D.NUM_SIDES):
        entry, d = _across(start, side), costs[start].get((side, NODE), NONE)
        if entry and d <= CAP:
            best[entry], used[entry] = d, {start, frozenset([(start, side), entry])}
            queues[d].append(entry)
    for d in range(CAP + 1):
        while queues[d]:
            entry = queues[d].popleft()
            h, side = entry
            if best[entry] != d or h in used[entry]:
                continue
            for to in range(7):
                after = d + costs[h].get((side, to), NONE)
                if after > CAP:
                    continue
                if to == NODE:
                    center = D.HEX_RC[h]
                    found[center] = min(found.get(center, NONE), after)
                    continue
                there = _across(h, to)
                if there is None or after >= best.get(there, NONE):
                    continue
                edge = frozenset([(h, to), there])
                if edge in used[entry]:
                    continue
                best[there] = after
                used[there] = used[entry] | {edge} | ({h} if D.HEX_RC[h] >= 0 else set())
                queues[after].append(there)
    return [found.get(r, NONE) for r in range(D.NUM_RCS)]


def build_distances(state):
    """The 25 x 25 distances; NONE for none within CAP lays."""
    costs = [hex_costs(state, h) for h in range(D.NUM_HEXES)]
    found = [_search(costs, r) for r in range(D.NUM_RCS)]
    return [[min(found[a][b], found[b][a]) for b in range(D.NUM_RCS)] for a in range(D.NUM_RCS)]


def corp_distances(state, centers, corp):
    """A corp's distance to each center, from its nearest token."""
    tokens = [r for r in range(D.NUM_RCS) if MAP.tokens(state, D.RC_HEX[r]) >> corp & 1]
    return [min([int(centers[t][r]) for t in tokens], default=NONE) for r in range(D.NUM_RCS)]
