"""Route solver; see solver.pxd.

The rules are those ``Route#revenue`` checks (``route.rb``,
``game/base.rb:1434-1625``) on the walks of ``Node#walk`` and ``Path#walk``
(``part/node.rb``, ``part/path.rb``), which Ruby's ``AutoRouter``
(``auto_router.rb``) searches. A route:

- has at least 2 stops and at most the train's distance. Every revenue
  center costs 1 (``visit_cost``), towns included, and D's 999 is no limit;
- counts every center it visits (``compute_stops`` keeps every visit for a
  numeric distance), each once (``check_cycles!``);
- includes a city with one of the corp's tokens (``check_route_token``);
- reaches an offboard, or a city whose slots hold only other corps' tokens,
  only at an end (``check_connected``, ``Node#blocks?``);
- crosses no hex side twice (``check_overlap``, keyed by hex and side; its
  town and node-pair keys never add a constraint in 1889). That holds
  within the route and across the corp's routes, so trains share no track
  but may share stops.

A center pays ``map_revenue``: its tile's value, an offboard's by phase, and
the D value to a D train (``route_base_revenue``).

**Segments.** Every path of a hex with a revenue center ends at the center,
and no other hex has one (``tests/g1889/test_routes.py``), so a route is a
sequence of centers joined by segments: track between two centers through
hexes without one. A segment walk takes the paths of the hex across a side
at that side only (a walk never reverses at a junction) and crosses no side
twice; each segment keeps its half-edges (hex * 6 + side) as a bitset.

**Routes.** Each route is generated once, from the lowest-numbered token
city on it, the anchor (lower token cities are off limits): first a right
ray from the anchor, then a left ray, the two sharing no center or
half-edge, with the left ray's first segment numbered above the right ray's,
which picks one of the route's two orientations. A ray may end at a
blocking center but not pass it. The routes, up to the longest train's
distance, form a forest stored in pre-order: a route's subtree holds the
routes that extend it, each of which keeps its track and adds stops.

**Trains.** The most trains k on earn, with some track taken, is the
better of train k running nothing and train k running a route r, which
earns r's revenue plus what trains k + 1 on earn with r's track taken too.
The search walks train k's forest, siblings in descending order of their
subtree's best revenue to train k. What the later trains earn can only drop
down a subtree, since each route keeps its parent's track, so the value at
a parent bounds its subtree: a subtree is cut once its best revenue plus
that bound cannot beat the best total, and the later trains' routes at the
parent are still their best at a child whose segment they miss. A call
needs the exact value only above a floor, and returns early below it.
Identical trains are interchangeable, so the next one takes a route only
from the first one's tree (its root at the anchor) on; every pair is still
tried once at least.
"""

from libc.stdint cimport int8_t, int16_t, int32_t, uint16_t, uint32_t, uint64_t
from libc.stdio cimport fprintf, stderr
from libc.stdlib cimport abort, realloc
from libc.string cimport memcpy, memset

from g1889.data.tables cimport (
    CORP_TOKENS, D_TRAIN, GAME_PHASE_5, HEX_EXIT_MASK, HEX_NEIGHBOR, HEX_RC, MAX_ROUTE_HEXES, NODE, NUM_CORPS,
    NUM_GAME_PHASES, NUM_HEXES, NUM_RCS, NUM_SIDES, NUM_SUPPLY_TILES, NUM_TRAIN_TYPES, PAIR_A, PAIR_B, PHASE_ON_TRAIN,
    PHASE_TRAIN_LIMIT, RC_D_REVENUE, RC_HEX, RC_OFFBOARD, RC_REVENUE, TILE_MASK, TILE_PATH_COUNT, TILE_PATHS, TILE_RC,
    TILE_REVENUE, TILE_SLOTS, TRAIN_DISTANCE, TRAIN_RUSTS_ON,
)
from g1889.entities.corp cimport corp_tokens_left
from g1889.entities.graph cimport graph_node
from g1889.entities.hexmap cimport hex_paths, hex_rotation, hex_tile, hex_tokens, map_blocked_for, map_revenue
from g1889.entities.phase cimport game_phase, next_rust_phase, phase_advance, phase_on_train_bought
from g1889.entities.trains cimport (
    corp_train_count, corp_train_total, pool_count, trains_cheapest_type, trains_limit, trains_set_count,
    trains_set_pool,
)
from g1889.entities.turn cimport turn_num_players
from g1889.state cimport CORP_FIELDS, GLOBALS, HEX_FIELDS, LAYOUT, ROUTE_HEX_WORDS, GameState, copy_row


cdef enum:
    ANY_ROUTE = 0                   # _Search.only
    VIA_ROUTE = 1
    OFF_ROUTE = 2

cdef enum:
    EDGE_WORDS = 5                  # half-edges hex * 6 + side: 312 bits
    NO_NODE = -1
    SORTED_SIBLINGS = 64            # siblings a walk orders by their best revenue; more go in pre-order


cdef struct _Segment:
    uint64_t edges[5]               # EDGE_WORDS
    int a, b                        # its centers, a < b
    int first_hex, num_hexes        # its hexes from a's to b's, in _Solver.hexes
    bint via                        # crosses or ends on _Solver.via


cdef struct _Node:                  # a route, and the root of the routes that extend it
    int32_t parent                  # the route it extends by one segment, or NO_NODE
    int32_t subtree_end             # one past its subtree's last node
    int32_t segment                 # the segment it adds
    int8_t end                      # the center it adds
    int8_t left                     # whether it extends the left ray
    int8_t anchor
    int8_t stops
    int8_t via                      # the route passes _Solver.via
    int8_t own                      # bit k: train k may take this route itself
    int16_t revenue[2]              # to other trains, to D trains
    int16_t best[4]                 # MAX_ROUTES: the most train k earns on a route in the subtree, or -1


cdef extern from *:
    """
    typedef struct {
        void* segments;
        int segment_cap;
        void* hexes;
        int hex_cap;
        void* adjacency;
        int adjacency_cap;
        void* nodes;
        int node_cap;
    } _SolverBuf;
    static __thread _SolverBuf _tls_solver_buf = {0};
    static inline _SolverBuf* _get_solver_buf(void) { return &_tls_solver_buf; }
    """
    ctypedef struct _SolverBuf:
        void* segments
        int segment_cap
        void* hexes
        int hex_cap
        void* adjacency
        int adjacency_cap
        void* nodes
        int node_cap
    _SolverBuf* _get_solver_buf() noexcept nogil


cdef struct _Solver:
    uint32_t tokens                 # centers with the corp's token
    uint32_t blocks                 # centers a route may end at but not pass
    int value[2][25]                # NUM_RCS: each center's pay to other trains and to D trains
    int max_stops                   # the longest train's distance, at most NUM_RCS
    int via                         # the hex a restricted search asks routes to pass, or -1
    bint has_via                    # whether any segment crosses or ends on ``via``
    _Segment* segments
    int num_segments, segment_cap
    int8_t* hexes
    int num_hexes, hex_cap
    int adjacency_start[26]         # NUM_RCS + 1: the segments at each center, CSR
    int* adjacency
    int adjacency_cap
    _Node* nodes
    int num_nodes, node_cap
    # The route being extended
    int anchor
    int right                       # the right ray's last node
    int right_first                 # the right ray's first segment
    uint32_t visited
    uint64_t used[5]
    int stops
    int revenue[2]


cdef struct _Search:
    int num_trains
    int kind[4]                     # MAX_ROUTES, longest train first: 1 for a D train
    int distance[4]
    bint repeats[5]                 # train k has train k - 1's type (False past the last)
    int next_type[4]                # the first train after k of another type
    int only[4]                     # the routes train k may take: any, those that pass _Solver.via, or the rest
    int bound[5]                    # the sum of the best single routes of trains k on


cdef void* _reserve(void* buffer, int* capacity, int count, size_t item) noexcept nogil:
    """``buffer`` with room for ``count`` items, doubling ``capacity`` as needed."""
    if count <= capacity[0]:
        return buffer
    capacity[0] = max(max(2 * capacity[0], count), 64)
    buffer = realloc(buffer, capacity[0] * item)
    if buffer == NULL:
        fprintf(stderr, b"solve_routes: out of memory\n")
        abort()
    return buffer


cdef inline bint _has(const uint64_t* bits, int i) noexcept nogil:
    return (bits[i >> 6] >> (i & 63)) & 1


cdef inline void _set_tile(GameState state, int hex, int tile, int rotation) noexcept nogil:
    state._data[LAYOUT.hexes_offset + hex * HEX_FIELDS.size + HEX_FIELDS.tile] = <int16_t>tile
    state._data[LAYOUT.hexes_offset + hex * HEX_FIELDS.size + HEX_FIELDS.rotation] = <int16_t>rotation


cdef inline void _toggle(uint64_t* bits, int i) noexcept nogil:
    bits[i >> 6] ^= (<uint64_t>1) << (i & 63)


cdef inline bint _overlaps(const uint64_t* a, const uint64_t* b) noexcept nogil:
    return ((a[0] & b[0]) | (a[1] & b[1]) | (a[2] & b[2]) | (a[3] & b[3]) | (a[4] & b[4])) != 0


cdef inline void _union(uint64_t* out, const uint64_t* a, const uint64_t* b) noexcept nogil:
    cdef int i
    for i in range(<int>EDGE_WORDS):
        out[i] = a[i] | b[i]


# =============================================================================
# SEGMENTS
# =============================================================================

cdef void _add_segment(_Solver* s, int a, int b, const uint64_t* used, const int8_t* trail,
                       int length) noexcept nogil:
    cdef _Segment* segment
    cdef int i
    s.segments = <_Segment*>_reserve(s.segments, &s.segment_cap, s.num_segments + 1, sizeof(_Segment))
    s.hexes = <int8_t*>_reserve(s.hexes, &s.hex_cap, s.num_hexes + length, sizeof(int8_t))
    segment = &s.segments[s.num_segments]
    memcpy(segment.edges, used, sizeof(segment.edges))
    segment.a = a
    segment.b = b
    segment.via = False
    if s.via >= 0:
        for i in range(length):
            if trail[i] == s.via:
                segment.via = True
                s.has_via = True
                break
    segment.first_hex = s.num_hexes
    segment.num_hexes = length
    memcpy(&s.hexes[s.num_hexes], trail, length)
    s.num_hexes += length
    s.num_segments += 1


cdef void _follow(GameState state, _Solver* s, int origin, int hex, int side, uint64_t* used, int8_t* trail,
                  int length) noexcept nogil:
    """Cross ``side`` of ``hex``, already in ``used``, and take each path of
    the hex across at that side (``Path#walk``). A path to its center closes a
    segment from center ``origin``, kept from its lower center; any other
    leaves through its other side unless the walk has crossed it."""
    cdef int across, entry, tile, rotation, k, pair, exit_
    if not (HEX_EXIT_MASK[hex] >> side & 1):
        return
    across = HEX_NEIGHBOR[hex][side]
    entry = side + 3 if side < 3 else side - 3
    if _has(used, across * <int>NUM_SIDES + entry):
        return
    if length == <int>MAX_ROUTE_HEXES:
        fprintf(stderr, b"solve_routes: a segment crosses more than MAX_ROUTE_HEXES %d hexes\n",
                <int>MAX_ROUTE_HEXES)
        abort()
    tile = hex_tile(state, across)
    rotation = hex_rotation(state, across)
    _toggle(used, across * <int>NUM_SIDES + entry)
    trail[length] = <int8_t>across
    for k in range(TILE_PATH_COUNT[tile]):
        pair = TILE_PATHS[tile][rotation][k]
        if PAIR_A[pair] == entry:
            exit_ = PAIR_B[pair]
        elif PAIR_B[pair] == entry:
            exit_ = PAIR_A[pair]
        else:
            continue
        if exit_ == <int>NODE:
            if origin < HEX_RC[across]:
                _add_segment(s, origin, HEX_RC[across], used, trail, length + 1)
        elif not _has(used, across * <int>NUM_SIDES + exit_):
            _toggle(used, across * <int>NUM_SIDES + exit_)
            _follow(state, s, origin, across, exit_, used, trail, length + 1)
            _toggle(used, across * <int>NUM_SIDES + exit_)
    _toggle(used, across * <int>NUM_SIDES + entry)


cdef void _find_segments(GameState state, _Solver* s) noexcept nogil:
    """Every segment on the map, then the segments at each center."""
    cdef uint64_t used[5]
    cdef int8_t trail[104]          # MAX_ROUTE_HEXES
    cdef int cursor[25]             # NUM_RCS
    cdef int v, hex, tile, rotation, k, side, i
    cdef _Segment* segment
    memset(used, 0, sizeof(used))
    for v in range(<int>NUM_RCS):
        hex = RC_HEX[v]
        tile = hex_tile(state, hex)
        rotation = hex_rotation(state, hex)
        trail[0] = <int8_t>hex
        for k in range(TILE_PATH_COUNT[tile]):
            side = PAIR_A[TILE_PATHS[tile][rotation][k]]  # each path joins a side to the center
            _toggle(used, hex * <int>NUM_SIDES + side)
            _follow(state, s, v, hex, side, used, trail, 1)
            _toggle(used, hex * <int>NUM_SIDES + side)
    if s.via >= 0 and not s.has_via:
        return
    memset(s.adjacency_start, 0, sizeof(s.adjacency_start))
    for i in range(s.num_segments):
        s.adjacency_start[s.segments[i].a + 1] += 1
        s.adjacency_start[s.segments[i].b + 1] += 1
    for v in range(<int>NUM_RCS):
        s.adjacency_start[v + 1] += s.adjacency_start[v]
        cursor[v] = s.adjacency_start[v]
    s.adjacency = <int*>_reserve(s.adjacency, &s.adjacency_cap, max(2 * s.num_segments, 1), sizeof(int))
    for i in range(s.num_segments):
        segment = &s.segments[i]
        s.adjacency[cursor[segment.a]] = i
        s.adjacency[cursor[segment.b]] = i
        cursor[segment.a] += 1
        cursor[segment.b] += 1


# =============================================================================
# ROUTES
# =============================================================================

cdef inline int _other(_Solver* s, int segment, int center) noexcept nogil:
    return s.segments[segment].b if s.segments[segment].a == center else s.segments[segment].a


cdef inline bint _open(_Solver* s, int segment, int end) noexcept nogil:
    return not (s.visited >> end & 1) and not _overlaps(s.segments[segment].edges, s.used)


cdef inline void _enter(_Solver* s, int segment, int end) noexcept nogil:
    cdef const uint64_t* edges = s.segments[segment].edges
    cdef int i
    for i in range(<int>EDGE_WORDS):
        s.used[i] |= edges[i]
    s.visited |= (<uint32_t>1) << end
    s.stops += 1
    s.revenue[0] += s.value[0][end]
    s.revenue[1] += s.value[1][end]


cdef inline void _leave(_Solver* s, int segment, int end) noexcept nogil:
    cdef const uint64_t* edges = s.segments[segment].edges
    cdef int i
    for i in range(<int>EDGE_WORDS):
        s.used[i] &= ~edges[i]
    s.visited &= ~((<uint32_t>1) << end)
    s.stops -= 1
    s.revenue[0] -= s.value[0][end]
    s.revenue[1] -= s.value[1][end]


cdef int _add_node(_Solver* s, int parent, int segment, int end, bint left) noexcept nogil:
    """Store the route being extended, which adds ``segment`` to route ``parent``."""
    cdef _Node* node
    s.nodes = <_Node*>_reserve(s.nodes, &s.node_cap, s.num_nodes + 1, sizeof(_Node))
    node = &s.nodes[s.num_nodes]
    node.parent = parent
    node.subtree_end = s.num_nodes + 1
    node.segment = segment
    node.end = <int8_t>end
    node.left = left
    node.anchor = <int8_t>s.anchor
    node.stops = <int8_t>s.stops
    node.via = s.segments[segment].via or (parent != NO_NODE and s.nodes[parent].via)
    node.revenue[0] = <int16_t>s.revenue[0]
    node.revenue[1] = <int16_t>s.revenue[1]
    s.num_nodes += 1
    return s.num_nodes - 1


cdef void _extend_left(_Solver* s, int center, int parent) noexcept nogil:
    """Store each extension of the left ray, at ``center``, by one segment,
    and extend it further; ``parent`` is the route extended."""
    cdef int i, segment, end, node
    for i in range(s.adjacency_start[center], s.adjacency_start[center + 1]):
        segment = s.adjacency[i]
        end = _other(s, segment, center)
        if (parent == s.right and segment <= s.right_first) or not _open(s, segment, end):
            continue
        _enter(s, segment, end)
        node = _add_node(s, parent, segment, end, True)
        if s.stops < s.max_stops and not (s.blocks >> end & 1):
            _extend_left(s, end, node)
        s.nodes[node].subtree_end = s.num_nodes
        _leave(s, segment, end)


cdef void _extend_right(_Solver* s, int center, int parent) noexcept nogil:
    """Store each extension of the right ray by one segment, then each left
    ray it allows, and extend the right ray further."""
    cdef int i, segment, end, node
    for i in range(s.adjacency_start[center], s.adjacency_start[center + 1]):
        segment = s.adjacency[i]
        end = _other(s, segment, center)
        if not _open(s, segment, end):
            continue
        _enter(s, segment, end)
        node = _add_node(s, parent, segment, end, False)
        if parent == NO_NODE:
            s.right_first = segment
        if s.stops < s.max_stops:
            s.right = node
            _extend_left(s, s.anchor, node)
            if not (s.blocks >> end & 1):
                _extend_right(s, end, node)
        s.nodes[node].subtree_end = s.num_nodes
        _leave(s, segment, end)


cdef inline void _enter_1(_Solver* s, int segment, int end) noexcept nogil:
    cdef const uint64_t* edges = s.segments[segment].edges
    cdef int i
    for i in range(<int>EDGE_WORDS):
        s.used[i] |= edges[i]
    s.visited |= (<uint32_t>1) << end
    s.stops += 1


cdef inline void _leave_1(_Solver* s, int segment, int end) noexcept nogil:
    cdef const uint64_t* edges = s.segments[segment].edges
    cdef int i
    for i in range(<int>EDGE_WORDS):
        s.used[i] &= ~edges[i]
    s.visited &= ~((<uint32_t>1) << end)
    s.stops -= 1


cdef void _extend_left_1(_Solver* s, int center, bint first, int kind, int rev, bint via_seen,
                         bint need_via, int* best) noexcept nogil:
    cdef int i, segment, end, next_rev
    cdef bint next_via
    for i in range(s.adjacency_start[center], s.adjacency_start[center + 1]):
        segment = s.adjacency[i]
        if first and segment <= s.right_first:
            continue
        end = _other(s, segment, center)
        if not _open(s, segment, end):
            continue
        next_rev = rev + s.value[kind][end]
        next_via = via_seen or s.segments[segment].via
        if (not need_via or next_via) and next_rev > best[0]:
            best[0] = next_rev
        if s.stops + 1 < s.max_stops and not (s.blocks >> end & 1):
            _enter_1(s, segment, end)
            _extend_left_1(s, end, False, kind, next_rev, next_via, need_via, best)
            _leave_1(s, segment, end)


cdef void _extend_right_1(_Solver* s, int center, bint at_anchor, int kind, int rev, bint via_seen,
                          bint need_via, int* best) noexcept nogil:
    cdef int i, segment, end, next_rev
    cdef bint next_via
    for i in range(s.adjacency_start[center], s.adjacency_start[center + 1]):
        segment = s.adjacency[i]
        end = _other(s, segment, center)
        if not _open(s, segment, end):
            continue
        next_rev = rev + s.value[kind][end]
        next_via = via_seen or s.segments[segment].via
        if (not need_via or next_via) and next_rev > best[0]:
            best[0] = next_rev
        if s.stops + 1 < s.max_stops:
            if at_anchor:
                s.right_first = segment
            _enter_1(s, segment, end)
            _extend_left_1(s, s.anchor, True, kind, next_rev, next_via, need_via, best)
            if not (s.blocks >> end & 1):
                _extend_right_1(s, end, False, kind, next_rev, next_via, need_via, best)
            _leave_1(s, segment, end)


cdef int _find_best_1(_Solver* s, int kind, bint need_via, int floor) noexcept nogil:
    """Single-train DFS without materializing the ``_Node`` forest."""
    cdef int best = max(floor, 0)
    cdef int anchor
    for anchor in range(<int>NUM_RCS):
        if not (s.tokens >> anchor & 1):
            continue
        s.anchor = anchor
        s.visited = (s.tokens & (((<uint32_t>1) << anchor) - 1)) | ((<uint32_t>1) << anchor)
        memset(s.used, 0, sizeof(s.used))
        s.stops = 1
        _extend_right_1(s, anchor, True, kind, s.value[kind][anchor], False, need_via, &best)
    return best


cdef void _find_routes(_Solver* s) noexcept nogil:
    cdef int anchor
    for anchor in range(<int>NUM_RCS):
        if not (s.tokens >> anchor & 1):
            continue
        s.anchor = anchor
        s.visited = (s.tokens & (((<uint32_t>1) << anchor) - 1)) | ((<uint32_t>1) << anchor)
        memset(s.used, 0, sizeof(s.used))
        s.stops = 1
        s.revenue[0] = s.value[0][anchor]
        s.revenue[1] = s.value[1][anchor]
        _extend_right(s, anchor, NO_NODE)


# =============================================================================
# TRAINS
# =============================================================================

cdef struct _Later:                 # what the trains after k earn after a route, and the routes they take
    int value                       # at most this; exactly this when exact
    bint exact
    int picks[4]                    # MAX_ROUTES: when exact, their routes (-1 for none)
    uint64_t edges[5]               # and those routes' track


cdef void _route_edges(_Solver* s, int node, uint64_t* edges) noexcept nogil:
    """Add route ``node``'s track to ``edges``."""
    while node != NO_NODE:
        _union(edges, edges, s.segments[s.nodes[node].segment].edges)
        node = s.nodes[node].parent


cdef int _walk(_Solver* s, _Search* q, int k, const uint64_t* used, int after, int root, int lo, int hi,
               const uint64_t* parent_edges, const _Later* later, int best, int* picks) noexcept nogil:
    """Search train ``k``'s routes in sibling subtrees ``lo`` to ``hi`` of
    the tree from node ``root`` (NO_NODE: they are roots), whose parent's
    track is ``parent_edges``, best subtree first (``_visit``). ``later``
    bounds what the trains after k earn after any of them, and ``best`` is
    the best total so far; returns the new best, with ``picks`` updated."""
    cdef int order[64]              # SORTED_SIBLINGS
    cdef int count = 0
    cdef int i = lo
    cdef int j
    while i < hi and count < <int>SORTED_SIBLINGS:
        j = count
        while j > 0 and s.nodes[order[j - 1]].best[k] < s.nodes[i].best[k]:
            order[j] = order[j - 1]
            j -= 1
        order[j] = i
        count += 1
        i = s.nodes[i].subtree_end
    if i < hi:                      # too many to order: pre-order
        i = lo
        while i < hi:
            best = _visit(s, q, k, used, after, root, i, parent_edges, later, best, picks)
            i = s.nodes[i].subtree_end
        return best
    for j in range(count):
        best = _visit(s, q, k, used, after, root, order[j], parent_edges, later, best, picks)
    return best


cdef int _visit(_Solver* s, _Search* q, int k, const uint64_t* used, int after, int root, int i,
                const uint64_t* parent_edges, const _Later* later, int best, int* picks) noexcept nogil:
    """Give train ``k`` route ``i``, unless it shares track with ``used``,
    is numbered ``after`` or below, or is not one train k may take, and
    search its subtree. What the later
    trains earn after its parent bounds what they earn after it, and is
    exact when their routes there still fit. A next train of k's type takes
    a route in i's tree or a later one."""
    cdef uint64_t edges[5]
    cdef uint64_t taken[5]
    cdef _Later here
    cdef _Node* node = &s.nodes[i]
    cdef int cap = node.best[k]
    cdef int next_after, floor, j
    if cap < 0 or cap + later.value <= best or node.subtree_end <= after + 1 \
            or _overlaps(s.segments[node.segment].edges, used):
        return best
    if root == NO_NODE:
        root = i
    next_after = root - 1 if q.repeats[k + 1] else NO_NODE
    _union(edges, parent_edges, s.segments[node.segment].edges)
    here = later[0]
    if i > after and node.own >> k & 1:
        if not (later.exact and not _overlaps(s.segments[node.segment].edges, later.edges)
                and not (next_after >= 0 and 0 <= later.picks[k + 1] <= next_after)):
            _union(taken, used, edges)
            floor = best - cap
            here.value = _solve(s, q, k + 1, taken, next_after, floor, here.picks)
            here.exact = here.value > floor
            memset(here.edges, 0, sizeof(here.edges))
            for j in range(k + 1, q.num_trains):
                if here.exact and here.picks[j] >= 0:
                    _route_edges(s, here.picks[j], here.edges)
        if node.revenue[q.kind[k]] + here.value > best:
            best = node.revenue[q.kind[k]] + here.value
            picks[k] = i
            for j in range(k + 1, q.num_trains):
                picks[j] = here.picks[j]
    elif here.exact and _overlaps(s.segments[node.segment].edges, here.edges):
        here.exact = False          # still a bound
    if cap + here.value > best and i + 1 < node.subtree_end:
        best = _walk(s, q, k, used, after, root, i + 1, node.subtree_end, edges, &here, best, picks)
    return best


cdef int _solve(_Solver* s, _Search* q, int k, const uint64_t* used, int after, int floor,
                int* picks) noexcept nogil:
    """The most trains ``k`` on earn with the half-edges ``used`` taken, when
    that is above ``floor``; otherwise at most ``floor``. Train k runs
    nothing, nor then do the trains of its type after it, or a route
    numbered above ``after`` (from train k - 1's tree on, when it has k's
    type, so each pair of identical trains' routes is tried at least once).
    ``picks[k:]`` gets the routes of a result above ``floor``, -1 for none."""
    cdef uint64_t empty[5]
    cdef _Later later
    cdef int best = max(floor, 0)
    cdef int k2, j
    if k == q.num_trains:
        return best
    for j in range(k, q.num_trains):
        picks[j] = -1
        later.picks[j] = -1
    if q.bound[k] <= best:
        return best
    memset(later.edges, 0, sizeof(later.edges))
    if k + 1 == q.num_trains:
        later.value = 0
        later.exact = True
    else:
        k2 = q.next_type[k]
        later.value = _solve(s, q, k2, used, NO_NODE, best, later.picks)
        later.exact = later.value > best and k2 == k + 1
        if later.value > best:
            best = later.value
            for j in range(k2, q.num_trains):
                picks[j] = later.picks[j]
                if later.picks[j] >= 0:
                    _route_edges(s, later.picks[j], later.edges)
        if k2 != k + 1:                 # the trains of k's type ran nothing: bound what they earn
            later.value = q.bound[k + 1]
        elif not later.exact and q.bound[k + 1] < later.value:
            later.value = q.bound[k + 1]
    memset(empty, 0, sizeof(empty))
    return _walk(s, q, k, used, after, NO_NODE, 0, s.num_nodes, empty, &later, best, picks)


cdef void _set_bests(_Solver* s, _Search* q) noexcept nogil:
    """Each node's best revenue to each train over its subtree, among the
    routes the train may take (those within its distance, and on or off
    ``_Solver.via`` as ``_Search.only`` asks), and the trains' best single
    routes."""
    cdef int i, k, parent
    cdef _Node* node
    memset(q.bound, 0, sizeof(q.bound))
    for i in range(s.num_nodes):
        node = &s.nodes[i]
        node.own = 0
        for k in range(q.num_trains):
            if node.stops <= q.distance[k] and (q.only[k] == ANY_ROUTE or (q.only[k] == VIA_ROUTE) == node.via):
                node.own |= <int8_t>(1 << k)
                node.best[k] = node.revenue[q.kind[k]]
            else:
                node.best[k] = -1
    for i in range(s.num_nodes - 1, -1, -1):
        parent = s.nodes[i].parent
        for k in range(q.num_trains):
            if parent != NO_NODE:
                s.nodes[parent].best[k] = max(s.nodes[parent].best[k], s.nodes[i].best[k])
            elif s.nodes[i].best[k] > q.bound[k]:
                q.bound[k] = s.nodes[i].best[k]
    for k in range(q.num_trains - 1, -1, -1):
        q.bound[k] += q.bound[k + 1]


# =============================================================================
# OUTPUT
# =============================================================================

cdef int _append(_Solver* s, int segment, int start, int8_t* hexes, int count) noexcept nogil:
    """Append the segment's hexes after the first, walking it from center ``start``."""
    cdef _Segment* seg = &s.segments[segment]
    cdef int k
    if count + seg.num_hexes - 1 > <int>MAX_ROUTE_HEXES:
        fprintf(stderr, b"solve_routes: a route crosses more than MAX_ROUTE_HEXES %d hexes\n",
                <int>MAX_ROUTE_HEXES)
        abort()
    for k in range(1, seg.num_hexes):
        hexes[count] = s.hexes[seg.first_hex + (k if seg.a == start else seg.num_hexes - 1 - k)]
        count += 1
    return count


cdef int _write_hexes(_Solver* s, int node, int8_t* hexes) noexcept nogil:
    """Route ``node``'s hexes from the end of its left ray, through the
    anchor, to the end of its right ray."""
    cdef int path[25]               # NUM_RCS: the route's nodes, last first: its left ray, then its right
    cdef int n = 0
    cdef int left = 0
    cdef int count = 1
    cdef int i
    while node != NO_NODE:
        path[n] = node
        n += 1
        node = s.nodes[node].parent
    while left < n and s.nodes[path[left]].left:
        left += 1
    hexes[0] = <int8_t>RC_HEX[s.nodes[path[0]].end if left else s.nodes[path[0]].anchor]
    for i in range(left):           # toward the anchor
        count = _append(s, s.nodes[path[i]].segment, s.nodes[path[i]].end, hexes, count)
    for i in range(n - 1, left - 1, -1):
        count = _append(s, s.nodes[path[i]].segment, _other(s, s.nodes[path[i]].segment, s.nodes[path[i]].end),
                        hexes, count)
    return count


cdef void _list_trains(const int* counts, _Search* q, int* train) noexcept nogil:
    """The search's trains for ``counts`` of each type, longest first, their
    types in ``train``."""
    cdef int t, n, k
    memset(q, 0, sizeof(_Search))
    for t in range(<int>NUM_TRAIN_TYPES - 1, -1, -1):
        for n in range(counts[t]):
            if q.num_trains == <int>MAX_ROUTES:
                fprintf(stderr, b"solve_routes: more than MAX_ROUTES %d trains\n", <int>MAX_ROUTES)
                abort()
            k = q.num_trains
            train[k] = t
            q.kind[k] = t == <int>D_TRAIN
            q.distance[k] = min(<int>TRAIN_DISTANCE[t], <int>NUM_RCS)
            q.repeats[k] = k > 0 and train[k - 1] == t
            q.num_trains += 1
    for k in range(q.num_trains - 1, -1, -1):
        q.next_type[k] = q.next_type[k + 1] if k + 1 < q.num_trains and q.repeats[k + 1] else k + 1


cdef inline int _longest(const _Search* q) noexcept nogil:
    """The longest train's distance: the trains come longest first."""
    return q.distance[0] if q.num_trains else 0


cdef inline void _attach_buf(_Solver* s) noexcept nogil:
    cdef _SolverBuf* buf = _get_solver_buf()
    s.segments = <_Segment*>buf.segments
    s.segment_cap = buf.segment_cap
    s.hexes = <int8_t*>buf.hexes
    s.hex_cap = buf.hex_cap
    s.adjacency = <int*>buf.adjacency
    s.adjacency_cap = buf.adjacency_cap
    s.nodes = <_Node*>buf.nodes
    s.node_cap = buf.node_cap


cdef inline void _release(_Solver* s) noexcept nogil:
    cdef _SolverBuf* buf = _get_solver_buf()
    buf.segments = s.segments
    buf.segment_cap = s.segment_cap
    buf.hexes = s.hexes
    buf.hex_cap = s.hex_cap
    buf.adjacency = s.adjacency
    buf.adjacency_cap = s.adjacency_cap
    buf.nodes = s.nodes
    buf.node_cap = s.node_cap


cdef bint _build_segments(GameState state, int corp, int max_stops, int via, _Solver* s) noexcept nogil:
    """Load the corp's centers and, if it has a token and a train that can
    run, the map's segments (each marked if it passes hex ``via``, -1 for
    none). Returns whether there is anything to search; if so, ``_release``
    after."""
    cdef int phase = game_phase(state)
    cdef int v, hex, k
    memset(s, 0, sizeof(_Solver))
    s.max_stops = max_stops
    s.via = via
    for v in range(<int>NUM_RCS):
        hex = RC_HEX[v]
        if hex_tokens(state, hex) >> corp & 1:
            s.tokens |= (<uint32_t>1) << v
        if TILE_RC[hex_tile(state, hex)] == <int>RC_OFFBOARD or map_blocked_for(state, hex, corp):
            s.blocks |= (<uint32_t>1) << v
        for k in range(2):
            s.value[k][v] = map_revenue(state, hex, phase, k)
    if s.tokens == 0 or max_stops < 2:
        return False
    _attach_buf(s)
    _find_segments(state, s)
    if via >= 0 and not s.has_via:
        _release(s)
        return False
    return True


cdef bint _build(GameState state, int corp, int max_stops, int via, _Solver* s) noexcept nogil:
    """``_build_segments`` plus the full route forest ``_find_routes``."""
    if not _build_segments(state, corp, max_stops, via, s):
        return False
    _find_routes(s)
    return True


cdef int _search(_Solver* s, _Search* q, int floor, int* picks) noexcept nogil:
    """The most ``q``'s trains earn on ``s``'s routes when that is above
    ``floor``, a revenue they are known to reach, else ``floor``; their
    routes in ``picks`` (-1 for none, and for all at ``floor``). A forest
    built for longer trains serves: each train takes routes within its own
    distance."""
    cdef uint64_t empty[5]
    cdef int k
    memset(empty, 0, sizeof(empty))
    for k in range(<int>MAX_ROUTES):
        picks[k] = -1
    if q.num_trains == 0:
        return max(floor, 0)
    _set_bests(s, q)
    return _solve(s, q, 0, empty, NO_NODE, floor, picks)


cdef int _search_via(_Solver* s, const _Search* q, int floor, int* picks) noexcept nogil:
    """The most ``q``'s trains earn with a route through ``s.via`` when that
    is above ``floor``, else ``floor``. One search for each train that may be
    the first to pass the hex: the trains before it keep off it, and those
    after it run anywhere. Trains of one type no longer stand for each other,
    but a train of the type of the one before it need not be first: the two
    would swap routes."""
    cdef _Search f
    cdef uint64_t empty[5]
    cdef int best = max(floor, 0)
    cdef int j, k
    memset(empty, 0, sizeof(empty))
    for j in range(q.num_trains):
        if q.repeats[j]:
            continue
        f = q[0]
        for k in range(q.num_trains):
            f.only[k] = OFF_ROUTE if k < j else (VIA_ROUTE if k == j else ANY_ROUTE)
            f.repeats[k] = q.repeats[k] and f.only[k] == f.only[k - 1]
        f.repeats[q.num_trains] = False
        for k in range(q.num_trains - 1, -1, -1):
            f.next_type[k] = f.next_type[k + 1] if k + 1 < q.num_trains and f.repeats[k + 1] else k + 1
        _set_bests(s, &f)
        if f.bound[j] == f.bound[j + 1] or f.bound[0] <= best:
            continue
        best = _solve(s, &f, 0, empty, NO_NODE, best, picks)
    return best


cdef inline void _held(GameState state, int corp, int* counts) noexcept nogil:
    cdef int t
    for t in range(<int>NUM_TRAIN_TYPES):
        counts[t] = corp_train_count(state, corp, t)


cdef int _solve_routes(GameState state, int corp, RouteSet* out, int floor) noexcept nogil:
    """``solve_routes``, given a revenue the corp is known to reach (0 for none)."""
    cdef _Solver s
    cdef _Search q
    cdef int counts[6]              # NUM_TRAIN_TYPES
    cdef int train[4]               # MAX_ROUTES
    cdef int picks[4]
    cdef int k, best
    assert out == NULL or floor == 0
    if out != NULL:
        out.revenue = 0
        out.num_routes = 0
    _held(state, corp, counts)
    _list_trains(counts, &q, train)
    if q.num_trains == 0:
        return 0
    if out == NULL and q.num_trains == 1:
        if not _build_segments(state, corp, q.distance[0], -1, &s):
            return 0
        best = _find_best_1(&s, q.kind[0], False, floor)
        _release(&s)
        return best
    if not _build(state, corp, _longest(&q), -1, &s):
        return 0
    best = _search(&s, &q, floor, picks)
    if out != NULL and best > 0:
        out.revenue = best
        for k in range(q.num_trains):
            if picks[k] < 0:
                continue
            out.train_type[out.num_routes] = train[k]
            out.route_revenue[out.num_routes] = s.nodes[picks[k]].revenue[q.kind[k]]
            out.num_hexes[out.num_routes] = _write_hexes(&s, picks[k], out.hexes[out.num_routes])
            out.num_routes += 1
    _release(&s)
    return best


cdef int solve_routes(GameState state, int corp, RouteSet* out) noexcept nogil:
    """The corp's maximum revenue over its trains this turn; with ``out``, the
    routes that earn it, one per train with a route, longest train first."""
    return _solve_routes(state, corp, out, 0)


cdef int solve_routes_via(GameState state, int corp, int hex, int floor, int extra_type, int extra_floor,
                          int* with_extra) noexcept nogil:
    """The corp's maximum revenue, given that it was ``floor`` before a
    change at ``hex`` that left every route it had and added only routes
    through the hex: a lay there (``MAP.lay``'s upgrades keep a tile's
    track, city slots, and revenue), or the corp's own token. Then the
    answer is ``floor`` or what a set of routes with one through the hex
    earns, which is all the search looks at. With ``extra_type`` >= 0, also
    the same in ``with_extra`` with one more train of that type, from
    ``extra_floor``, on the same route forest."""
    cdef _Solver s
    cdef _Search q
    cdef int counts[6]              # NUM_TRAIN_TYPES
    cdef int train[4]               # MAX_ROUTES
    cdef int picks[4]
    cdef int best = floor
    cdef int longest
    _held(state, corp, counts)
    _list_trains(counts, &q, train)
    longest = _longest(&q)
    if extra_type >= 0:
        with_extra[0] = extra_floor
        longest = max(longest, min(<int>TRAIN_DISTANCE[extra_type], <int>NUM_RCS))
    if q.num_trains == 1 and extra_type < 0:
        if not _build_segments(state, corp, longest, hex, &s):
            return floor
        best = _find_best_1(&s, q.kind[0], True, floor)
        _release(&s)
        return best
    if q.num_trains == 0 and extra_type >= 0:
        if not _build_segments(state, corp, longest, hex, &s):
            return floor
        with_extra[0] = _find_best_1(&s, extra_type == <int>D_TRAIN, True, extra_floor)
        _release(&s)
        return floor
    if not _build(state, corp, longest, hex, &s):
        return floor
    if q.num_trains:
        best = _search_via(&s, &q, floor, picks)
    if extra_type >= 0:
        counts[extra_type] += 1
        _list_trains(counts, &q, train)
        with_extra[0] = _search_via(&s, &q, extra_floor, picks)
    _release(&s)
    return best


# =============================================================================
# LAYS
# =============================================================================
#
# What each of many lays on one map adds to a corp's run (``solve_lays``). A
# route the lay makes possible or better takes a segment over a path it adds,
# or stops at its center. So the map's segments are found once, for every corp
# (``lay_map``), and a lay adds its own. With at most 64 of them, a route is a
# word, and so is what it leaves the other trains: every segment that shares
# no track with it. A first walk of the corp's routes finds the best one for
# each train, through the lay and not, which settles most lays. For the rest,
# a second keeps those that could be part of a better set, usually few.

cdef extern from *:
    int __builtin_ctzll(unsigned long long) noexcept nogil

# From how many on _solve_lay solves instead; see set_lay_limits.
cdef int _MAX_SEGMENTS = LAY_SEGMENTS
cdef int _MAX_ROUTES = SET_ROUTES

cdef enum:
    SET_ROUTES = 1000               # the routes _best_set chooses from
    REVENUE_STEP = 10               # every center pays a multiple of it
    REVENUE_STEPS = 256


cdef struct _Set:                   # the choice of one route for each train
    const _Search* q
    int most[4]                     # MAX_ROUTES: each train's best route,
    int rest[5]                     # and the sum of them from train k on
    int bar[2][4]                   # what a route off and through the lay must earn a train to be worth trying
    int count                       # the routes worth trying, past SET_ROUTES too many
    uint64_t segments[1000]
    uint64_t clash[1000]            # the segments that share track with it
    int16_t revenue[2][1000]        # to other trains, to D trains
    int8_t stops[1000]
    int8_t via[1000]
    uint16_t order[4][1000]         # each train type's, best first, by its first train
    int length[4]
    int best


cdef struct _Lay:                   # the map with a lay on it, for one corp
    LayMap map
    uint32_t live                   # the paths it adds that have segments
    uint64_t via                    # the segments that make a route new
    uint32_t blocks                 # as _Solver's
    int value[2][25]
    int max_stops
    int anchor
    uint64_t later                  # the segments above the right ray's first
    int top[2][2][26]               # the best route off and through the lay, for other trains and D's, by its stops
    _Set* set                       # keep the routes worth trying here, or NULL to find the best ones


cdef struct _Network:               # a corp's, before any lay
    int corp
    const LayRun* runs
    _Search q[2]                    # their trains
    bint shared                     # one walk serves both: the second's routes are among the first's
    int value[2][2][25]             # each run's _Lay.value
    uint32_t tokens
    uint32_t blocks
    uint32_t reached                # the centers its routes can stop at


cdef void _join_arms(_Solver* s, int first, int second, int hex, int a, int b) noexcept nogil:
    """The segments over path (``a``, ``b``) of a hex without a center, from
    the walks out of side a (``first`` to ``second``) and out of b (the rest),
    each of which counts both sides as crossed."""
    cdef uint64_t own[5]
    cdef uint64_t edges[5]
    cdef int end = s.num_segments
    cdef int i, j, k
    memset(own, 0, sizeof(own))
    _toggle(own, hex * <int>NUM_SIDES + a)
    _toggle(own, hex * <int>NUM_SIDES + b)
    for i in range(first, second):
        for j in range(second, end):
            for k in range(<int>EDGE_WORDS):
                edges[k] = s.segments[i].edges[k] & ~own[k]
            if not _overlaps(edges, s.segments[j].edges):
                _union(edges, edges, s.segments[j].edges)
                _add_segment(s, s.segments[i].b, s.segments[j].b, edges, NULL, 0)


cdef uint32_t _lay_segments(GameState laid, _Solver* s, int hex, uint32_t added) noexcept nogil:
    """The segments over the paths ``added`` to the hex, laid on ``laid``, among
    walks that end at no center (``a`` is NO_NODE). One that takes two of the
    paths comes twice. Returns the paths that have any, which decide them."""
    cdef uint64_t used[5]
    cdef int8_t trail[104]          # MAX_ROUTE_HEXES
    cdef int tile = hex_tile(laid, hex)
    cdef int rotation = hex_rotation(laid, hex)
    cdef uint32_t live = 0
    cdef int k, pair, a, b, first, second, k_end
    trail[0] = <int8_t>hex
    memset(used, 0, sizeof(used))
    s.num_segments = s.num_hexes = 0
    for k in range(TILE_PATH_COUNT[tile]):
        pair = TILE_PATHS[tile][rotation][k]
        if not (added >> pair & 1):
            continue
        a, b = PAIR_A[pair], PAIR_B[pair]
        first = s.num_segments
        _toggle(used, hex * <int>NUM_SIDES + a)
        if b == <int>NODE:
            _follow(laid, s, NO_NODE, hex, a, used, trail, 1)
            for second in range(first, s.num_segments):
                s.segments[second].a = HEX_RC[hex]
            live |= ((<uint32_t>1) << pair) if s.num_segments > first else 0
        else:
            _toggle(used, hex * <int>NUM_SIDES + b)
            _follow(laid, s, NO_NODE, hex, a, used, trail, 1)
            second = s.num_segments
            if second > first:
                _follow(laid, s, NO_NODE, hex, b, used, trail, 1)
                k_end = s.num_segments
                _join_arms(s, first, second, hex, a, b)
                live |= ((<uint32_t>1) << pair) if s.num_segments > k_end else 0
            _toggle(used, hex * <int>NUM_SIDES + b)
        _toggle(used, hex * <int>NUM_SIDES + a)
    return live


cdef void _add_to_map(LayMap* m, const _Solver* s) noexcept nogil:
    """Add ``s``'s segments; ``m.count`` stops past LAY_SEGMENTS when they are too many."""
    cdef const _Segment* segment
    cdef uint64_t bit
    cdef int i, j
    for i in range(s.num_segments):
        segment = &s.segments[i]
        if segment.a == NO_NODE or segment.a == segment.b:
            continue
        if m.count >= _MAX_SEGMENTS:
            m.count = <int>LAY_SEGMENTS + 1
            return
        bit = (<uint64_t>1) << m.count
        m.ends[m.count] = <uint8_t>(segment.a ^ segment.b)
        memcpy(m.edges[m.count], segment.edges, sizeof(segment.edges))
        m.clash[m.count] = bit
        for j in range(m.count):
            if _overlaps(m.edges[j], segment.edges):
                m.clash[j] |= bit
                m.clash[m.count] |= (<uint64_t>1) << j
        m.at[segment.a] |= bit
        m.at[segment.b] |= bit
        m.count += 1


cdef void lay_map(GameState state, LayMap* m) noexcept nogil:
    """Load the map's segments."""
    cdef _Solver s
    memset(&s, 0, sizeof(_Solver))
    s.via = -1
    _attach_buf(&s)
    _find_segments(state, &s)
    memset(m, 0, sizeof(LayMap))
    _add_to_map(m, &s)
    _release(&s)


cdef uint32_t _reached(const LayMap* m, uint32_t tokens, uint32_t blocks) noexcept nogil:
    """The centers the corp's routes can stop at."""
    cdef uint32_t reached = tokens
    cdef uint32_t onward = tokens
    cdef uint64_t options
    cdef int v, end
    while onward:
        v = __builtin_ctzll(onward)
        onward &= onward - 1
        options = m.at[v]
        while options:
            end = m.ends[__builtin_ctzll(options)] ^ v
            options &= options - 1
            if not (reached >> end & 1):
                reached |= (<uint32_t>1) << end
                onward |= ((<uint32_t>1) << end) & ~blocks
    return reached


cdef inline void _meet(_Lay* w, uint64_t segments, uint64_t clash, int stops, const int* revenue) noexcept nogil:
    """One route: note its revenue among the best, or keep it if it is worth trying."""
    cdef _Set* c = w.set
    cdef bint via = (segments & w.via) != 0
    cdef int k, n
    if c == NULL:
        w.top[via][0][stops] = max(w.top[via][0][stops], revenue[0])
        w.top[via][1][stops] = max(w.top[via][1][stops], revenue[1])
        return
    for k in range(c.q.num_trains):
        if stops <= c.q.distance[k] and revenue[c.q.kind[k]] > c.bar[via][k]:
            n = min(c.count, <int>SET_ROUTES - 1)
            c.segments[n], c.clash[n] = segments, clash
            c.revenue[0][n], c.revenue[1][n] = <int16_t>revenue[0], <int16_t>revenue[1]
            c.stops[n], c.via[n] = <int8_t>stops, via
            c.count += 1
            return


cdef void _sort_routes(_Set* c, int k) noexcept nogil:
    """The routes worth trying for train ``k``, best first (a counting sort)."""
    cdef int16_t start[256]         # REVENUE_STEPS: by revenue, downward
    cdef const int16_t* revenue = c.revenue[c.q.kind[k]]
    cdef int i, step, at = 0
    memset(start, 0, sizeof(start))
    for i in range(c.count):
        if c.stops[i] <= c.q.distance[k] and revenue[i] > c.bar[c.via[i]][k]:
            start[revenue[i] // <int>REVENUE_STEP] += 1
    for step in range(<int>REVENUE_STEPS - 1, -1, -1):
        at += start[step]
        start[step] = <int16_t>(at - start[step])
    c.length[k] = at
    for i in range(c.count):
        if c.stops[i] <= c.q.distance[k] and revenue[i] > c.bar[c.via[i]][k]:
            step = revenue[i] // <int>REVENUE_STEP
            c.order[k][start[step]] = <uint16_t>i
            start[step] += 1


cdef void _ray(_Lay* w, int center, bint right, uint64_t options, uint64_t segments, uint64_t clash,
               uint32_t visited, int stops, const int* revenue) noexcept nogil:
    """Meet each extension of the route by one of the segments ``options`` at
    the end ``center`` of its right or left ray, and extend it further (Routes,
    above)."""
    cdef int next_[2]
    cdef int i, end
    cdef uint64_t with_, clash_with
    cdef uint32_t seen
    options &= ~clash
    while options:
        i = __builtin_ctzll(options)
        options &= options - 1
        end = w.map.ends[i] ^ center
        if visited >> end & 1:
            continue
        with_, clash_with = segments | (<uint64_t>1) << i, clash | w.map.clash[i]
        next_[0], next_[1] = revenue[0] + w.value[0][end], revenue[1] + w.value[1][end]
        _meet(w, with_, clash_with, stops + 1, next_)
        if stops + 1 >= w.max_stops:
            continue
        seen = visited | (<uint32_t>1) << end
        if right:
            if center == w.anchor:
                w.later = ~(((<uint64_t>2) << i) - 1)
            _ray(w, w.anchor, False, w.map.at[w.anchor] & w.later, with_, clash_with, seen, stops + 1, next_)
        if not (w.blocks >> end & 1):
            _ray(w, end, right, w.map.at[end], with_, clash_with, seen, stops + 1, next_)


cdef void _walk_routes(_Lay* w, uint32_t tokens) noexcept nogil:
    cdef int revenue[2]
    cdef uint32_t left = tokens
    while left:
        w.anchor = __builtin_ctzll(left)
        left &= left - 1
        revenue[0], revenue[1] = w.value[0][w.anchor], w.value[1][w.anchor]
        _ray(w, w.anchor, True, w.map.at[w.anchor], 0, 0,
             (tokens & (((<uint32_t>1) << w.anchor) - 1)) | (<uint32_t>1) << w.anchor, 1, revenue)


cdef void _choose(_Set* c, int k, int first, int after, uint64_t taken, int total, bint via) noexcept nogil:
    """Give trains ``k`` on their routes. Train k - 1, of the type whose first
    train is ``first``, took the route at ``after`` in its order: one of the
    same type starts past it."""
    cdef int start = 0
    cdef int j, i, revenue
    if k == c.q.num_trains:
        if via and total > c.best:
            c.best = total
        return
    if c.q.repeats[k]:
        start = after + 1
    else:
        first = k
    for j in range(start, c.length[first]):
        i = c.order[first][j]
        revenue = total + c.revenue[c.q.kind[k]][i]
        if revenue + c.rest[k + 1] <= c.best:
            break
        if not (c.clash[i] & taken) and (via or c.via[i] or k + 1 < c.q.num_trains):
            _choose(c, k + 1, first, j, taken | c.segments[i], revenue, via or c.via[i])
    if total + c.rest[k + 1] > c.best:
        _choose(c, k + 1, first, c.length[first], taken, total, via)


cdef int _best_set(_Lay* w, const _Search* q, uint32_t tokens, int floor) noexcept nogil:
    """The most the trains earn with one of them through the lay when that is
    above ``floor``, else ``floor``; -1 if there are too many routes to try.
    ``w.top`` holds the best single routes."""
    cdef _Set c
    cdef int on[4]                  # MAX_ROUTES: each train's best route through the lay
    cdef int least = 1 << 30        # what putting one train through it costs
    cdef int k, j, n, off
    c.rest[q.num_trains] = 0
    for k in range(q.num_trains - 1, -1, -1):
        on[k] = off = 0
        for n in range(2, q.distance[k] + 1):
            off, on[k] = max(off, w.top[0][q.kind[k]][n]), max(on[k], w.top[1][q.kind[k]][n])
        c.most[k] = max(on[k], off)
        c.rest[k] = c.rest[k + 1] + c.most[k]
        if on[k]:
            least = min(least, c.most[k] - on[k])
    if c.rest[0] - least <= floor:
        return floor
    if q.num_trains == 1:
        return on[0]
    # A route is worth trying if it beats the floor with every other train on its best one.
    c.q, c.best, c.count = q, floor, 0
    for k in range(q.num_trains):
        c.bar[1][k] = floor - c.rest[0] + c.most[k]
        c.bar[0][k] = 1 << 30
        for j in range(q.num_trains):
            if j != k and on[j]:
                c.bar[0][k] = min(c.bar[0][k], c.bar[1][k] + c.most[j] - on[j])
    w.set = &c
    _walk_routes(w, tokens)
    w.set = NULL
    if c.count > _MAX_ROUTES:
        return -1
    for k in range(q.num_trains):
        if not q.repeats[k]:
            _sort_routes(&c, k)
    _choose(&c, 0, 0, 0, 0, 0, False)
    return c.best


cdef int _solve_lay(GameState laid, int corp, const LayRun* run, int hex, int floor) noexcept nogil:
    """The same by ``solve_routes_via``, for a map or a corp with too many routes."""
    cdef int phase_slot = LAYOUT.global_offset + GLOBALS.game_phase
    cdef int trains = _corp_slot(corp, CORP_FIELDS.trains)
    cdef int16_t kept[7]            # NUM_TRAIN_TYPES + 1
    cdef int t, revenue
    memcpy(kept, &laid._data[trains], <int>NUM_TRAIN_TYPES * sizeof(int16_t))
    kept[<int>NUM_TRAIN_TYPES] = laid._data[phase_slot]
    for t in range(<int>NUM_TRAIN_TYPES):
        laid._data[trains + t] = <int16_t>run.counts[t]
    laid._data[phase_slot] = <int16_t>run.phase
    revenue = solve_routes_via(laid, corp, hex, floor, -1, 0, NULL)
    memcpy(&laid._data[trains], kept, <int>NUM_TRAIN_TYPES * sizeof(int16_t))
    laid._data[phase_slot] = kept[<int>NUM_TRAIN_TYPES]
    return revenue


cdef bint _load_lay(GameState state, GameState laid, const LayMap* m, const _Network* net, _Solver* s, Lay* lay,
                    _Lay* w) noexcept nogil:
    """Put the lay on ``laid`` and in ``w``. Returns whether it could change the
    corp's routes: only if they stop at its center, or at an end of one of
    its segments."""
    cdef int center = HEX_RC[lay.hex]
    cdef uint32_t onward
    cdef bint changes = center >= 0 and net.reached >> center & 1
    cdef int i, a, b
    _set_tile(laid, lay.hex, lay.tile, lay.rotation)
    w.live = _lay_segments(laid, s, lay.hex, TILE_MASK[lay.tile][lay.rotation] & ~hex_paths(state, lay.hex))
    w.blocks = net.blocks
    if center >= 0 and not map_blocked_for(laid, lay.hex, net.corp):
        w.blocks &= ~((<uint32_t>1) << center)
    lay.reaches = w.blocks != net.blocks
    onward = (net.reached & ~w.blocks) | net.tokens
    for i in range(s.num_segments):
        a, b = s.segments[i].a, s.segments[i].b
        if a != NO_NODE and (onward >> a | onward >> b) & 1:
            changes = True
            lay.reaches = lay.reaches or not (net.reached >> a & net.reached >> b & 1)
    if changes:
        memcpy(&w.map, m, sizeof(LayMap))
        _add_to_map(&w.map, s)
        w.via = w.map.at[center] if center >= 0 else ~(((<uint64_t>1) << m.count) - 1)
        w.max_stops = 0             # no walk yet
    return changes


cdef int _solve_run(GameState laid, const _Network* net, _Solver* s, const Lay* lay, _Lay* w, int r,
                    int floor) noexcept nogil:
    """The most run ``r`` earns with one of its trains through the lay when that
    is above ``floor``, else ``floor``."""
    cdef int center = HEX_RC[lay.hex]
    cdef int k, revenue = -1
    if net.q[r].num_trains == 0:
        return floor
    if w.map.count <= <int>LAY_SEGMENTS:
        if w.max_stops == 0 or not net.shared:
            memcpy(w.value, net.value[r], sizeof(w.value))
            if center >= 0:
                for k in range(2):
                    w.value[k][center] = map_revenue(laid, lay.hex, net.runs[r].phase, k)
            w.max_stops = _longest(&net.q[r])
            memset(w.top, 0, sizeof(w.top))
            _walk_routes(w, net.tokens)
        revenue = _best_set(w, &net.q[r], net.tokens, floor)
    if revenue < 0:                 # too many segments or routes: the other solver, which needs the buffers
        _release(s)
        revenue = _solve_lay(laid, net.corp, &net.runs[r], lay.hex, floor)
        _attach_buf(s)
    return revenue


cdef void solve_lays(GameState state, GameState laid, const LayMap* m, int corp, const LayRun* runs, int num_runs,
                     Lay* lays, int count, LayRule rule) noexcept nogil:
    """See solver.pxd."""
    cdef _Network net
    cdef _Solver s
    cdef _Lay w
    cdef int train[4]               # MAX_ROUTES
    cdef int best[2]                # with a rule, the best lay's gains so far
    cdef uint32_t live[675]         # MAX_LAYS
    cdef int i, j, k, r, v, hex, floor
    cdef bint changes
    cdef bint astray                # GRAPH, whose walks can miss a path, reaches other centers than the routes
    cdef bint level                 # with ``best`` so far
    best[0] = best[1] = 0
    net.corp, net.runs, net.tokens, net.blocks = corp, runs, 0, 0
    for v in range(<int>NUM_RCS):
        hex = RC_HEX[v]
        if hex_tokens(state, hex) >> corp & 1:
            net.tokens |= (<uint32_t>1) << v
        if TILE_RC[hex_tile(state, hex)] == <int>RC_OFFBOARD or map_blocked_for(state, hex, corp):
            net.blocks |= (<uint32_t>1) << v
        for r in range(num_runs):
            for k in range(2):
                net.value[r][k][v] = map_revenue(state, hex, runs[r].phase, k)
    for r in range(num_runs):
        _list_trains(runs[r].counts, &net.q[r], train)
    net.shared = num_runs == 2 and runs[0].phase == runs[1].phase
    # Without the whole map, a route could stop anywhere.
    net.reached = _reached(m, net.tokens, net.blocks) if m.count <= <int>LAY_SEGMENTS else ~(<uint32_t>0)
    astray = False
    for v in range(<int>NUM_RCS):
        astray = astray or graph_node(state, corp, RC_HEX[v]) != <int>(net.reached >> v & 1)
    memset(&s, 0, sizeof(_Solver))
    s.via = -1
    _attach_buf(&s)
    w.set = NULL
    copy_row(laid, state)
    for i in range(count):
        lays[i].gain[0] = lays[i].gain[1] = 0
        lays[i].legal = False
        changes = _load_lay(state, laid, m, &net, &s, &lays[i], &w)
        lays[i].reaches = lays[i].reaches or astray
        live[i] = w.live
        j = i - 1                   # a lay on the same hex that does the same
        while changes and j >= 0 and lays[j].hex == lays[i].hex:
            if (live[j] == live[i] and TILE_REVENUE[lays[j].tile] == TILE_REVENUE[lays[i].tile]
                    and TILE_SLOTS[lays[j].tile] == TILE_SLOTS[lays[i].tile] and lays[j].gain[0] != ILLEGAL):
                lays[i].gain = lays[j].gain
                changes = False
            j -= 1
        level = rule != NULL
        for r in range(num_runs if changes else 0):
            floor = runs[r].revenue + (max(best[r] - <int>REVENUE_STEP, 0) if level else 0)
            lays[i].gain[r] = _solve_run(laid, &net, &s, &lays[i], &w, r, floor) - runs[r].revenue
            if level and lays[i].gain[r] < best[r]:
                lays[i].gain[0] = WORSE
                break
            level = level and lays[i].gain[r] == best[r]
        if rule != NULL and changes and lays[i].gain[0] >= 0 and lays[i].gain[0] + lays[i].gain[1]:
            lays[i].legal = rule(state, corp, lays[i].hex, lays[i].tile, lays[i].rotation)
            if lays[i].legal:
                best = lays[i].gain
            else:
                lays[i].gain[0] = ILLEGAL
        _set_tile(laid, lays[i].hex, hex_tile(state, lays[i].hex), hex_rotation(state, lays[i].hex))
    _release(&s)


# =============================================================================
# CACHE AND PYTHON ENTRY POINTS
# =============================================================================

cdef inline int _corp_slot(int corp, int field) noexcept nogil:
    return LAYOUT.corps_offset + corp * CORP_FIELDS.size + field


cdef int route_max(GameState state, int corp) noexcept nogil:
    """The corp's maximum revenue, solved again only when ``route_dirty`` marks
    its ``route_cache`` stale; the solve also writes ``route_hexes``."""
    cdef int dirty_slot = LAYOUT.global_offset + GLOBALS.route_dirty
    cdef int cache_slot = _corp_slot(corp, CORP_FIELDS.route_cache)
    cdef int hexes_slot = _corp_slot(corp, CORP_FIELDS.route_hexes)
    cdef int dirty = state._data[dirty_slot]
    cdef uint16_t words[4]          # ROUTE_HEX_WORDS
    cdef RouteSet routes
    cdef int i, k, hex
    if dirty >> corp & 1:
        state._data[cache_slot] = <int16_t>solve_routes(state, corp, &routes)
        memset(words, 0, sizeof(words))
        for i in range(routes.num_routes):
            for k in range(routes.num_hexes[i]):
                hex = routes.hexes[i][k]
                words[hex >> 4] |= <uint16_t>(1 << (hex & 15))
        for i in range(<int>ROUTE_HEX_WORDS):
            state._data[hexes_slot + i] = <int16_t>words[i]
        state._data[dirty_slot] = <int16_t>(dirty & ~(1 << corp))
    return state._data[cache_slot]


cdef bint route_hex(GameState state, int corp, int hex) noexcept nogil:
    """Whether the hex is on one of the routes that earn the corp's route
    max, read raw from ``route_hexes``: fresh after ``route_max``."""
    return <uint16_t>state._data[_corp_slot(corp, CORP_FIELDS.route_hexes) + (hex >> 4)] >> (hex & 15) & 1


cdef bint trim_trains_to_limit(GameState state, int corp) noexcept nogil:
    """Discard ``corp``'s smallest trains on ``state`` until it fits the
    phase's train limit. Every larger train dominates every smaller one in
    1889 (strictly longer reach, non-decreasing revenue), so keeping the
    largest trains achieves the exact maximum revenue over all legal discards.
    Returns whether any train was discarded."""
    cdef int excess = corp_train_total(state, corp) - trains_limit(state)
    cdef int t, count, drop
    if excess <= 0:
        return False
    for t in range(<int>NUM_TRAIN_TYPES):
        count = corp_train_count(state, corp, t)
        if count <= 0:
            continue
        drop = count if count < excess else excess
        trains_set_count(state, corp, t, count - drop)
        excess -= drop
        if excess == 0:
            break
    return True


cdef int route_max_within_limit(GameState state, int corp, int floor) noexcept nogil:
    """``corp``'s maximum revenue on ``state`` after discarding excess trains
    down to the phase's train limit (mutating ``state`` if crowded)."""
    if trim_trains_to_limit(state, corp):
        floor = 0
    return _solve_routes(state, corp, NULL, floor)


cdef int route_max_after_purchase(GameState state, GameState scratch, int corp, int train_type,
                                  int trade_in) noexcept nogil:
    """See solver.pxd. The purchase is the engine's: the traded train goes to
    the pool first (``TRAINS.trade_in_for_d``), where a 4 rusts as phase D
    begins, then ``phase_on_train_bought``, and any crowded excess is trimmed
    to the new phase's train limit. The caller keeps the corp within
    ``MAX_ROUTES`` trains. One more train in the same phase earns no less
    than the corp's route max now, which is then the search's floor."""
    cdef bint started
    copy_row(scratch, state)
    if trade_in >= 0:
        trains_set_count(scratch, corp, trade_in, corp_train_count(scratch, corp, trade_in) - 1)
        trains_set_pool(scratch, trade_in, pool_count(scratch, trade_in) + 1)
    trains_set_count(scratch, corp, train_type, corp_train_count(scratch, corp, train_type) + 1)
    started = phase_on_train_bought(scratch, train_type)
    return route_max_within_limit(scratch, corp, 0 if started or trade_in >= 0 else route_max(state, corp))


cdef void routes_refresh_hypotheticals(GameState state, GameState scratch, int corp) noexcept nogil:
    """Recompute the corp's ``route_after_rust`` and ``route_with_next`` if
    ``hyp_dirty`` marks them stale (solver.pxd), each on ``scratch``, a state
    of ``state``'s capacity, after refreshing its route cache. Whatever makes a
    corp's routes stale marks its hypotheticals too, so if these are clean, so
    is the route cache."""
    cdef int dirty_slot = LAYOUT.global_offset + GLOBALS.hyp_dirty
    cdef int dirty = state._data[dirty_slot]
    cdef int now, phase, rust, next_type, held, after_rust, with_next, rusted, t
    if not (dirty >> corp & 1):
        return
    now = route_max(state, corp)
    if corp_tokens_left(state, corp) == CORP_TOKENS[corp]:
        state._data[_corp_slot(corp, CORP_FIELDS.route_after_rust)] = 0
        state._data[_corp_slot(corp, CORP_FIELDS.route_with_next)] = 0
        state._data[dirty_slot] = <int16_t>(dirty & ~(1 << corp))
        return
    phase = game_phase(state)
    rust = next_rust_phase(phase)
    next_type = trains_cheapest_type(state)
    held = corp_train_total(state, corp)
    after_rust = now
    with_next = now
    if rust >= 0 and held:
        rusted = 0
        for t in range(<int>NUM_TRAIN_TYPES):
            if TRAIN_RUSTS_ON[t] == PHASE_ON_TRAIN[rust]:
                rusted += corp_train_count(state, corp, t)
        if rusted == held:
            after_rust = 0
        elif rusted > 0 or held > PHASE_TRAIN_LIMIT[rust] or (phase < <int>GAME_PHASE_5 <= rust):
            copy_row(scratch, state)
            while game_phase(scratch) < rust:
                phase_advance(scratch)
            after_rust = route_max_within_limit(
                scratch, corp, now if rusted == 0 and held <= PHASE_TRAIN_LIMIT[rust] else 0,
            )
    if next_type >= 0 and held < trains_limit(state):
        with_next = route_max_after_purchase(state, scratch, corp, next_type, -1)
    state._data[_corp_slot(corp, CORP_FIELDS.route_after_rust)] = <int16_t>after_rust
    state._data[_corp_slot(corp, CORP_FIELDS.route_with_next)] = <int16_t>with_next
    state._data[dirty_slot] = <int16_t>(dirty & ~(1 << corp))


cdef inline int _check(int corp) except -1:
    assert 0 <= corp < <int>NUM_CORPS, f"corp {corp} out of range"
    return 0


cpdef int max_route_revenue(GameState state, int corp):
    """The corp's maximum revenue over its trains, cached in ``route_cache``."""
    _check(corp)
    return route_max(state, corp)


cpdef list best_routes_py(GameState state, int corp):
    """The routes ``solve_routes`` picks, one dict per train with a route,
    longest train first: ``train`` (its type), ``revenue``, ``hexes`` (hex
    indices in route order, each stop once), and ``stops`` (the hexes of its
    revenue centers, in order). The cache is left as it is."""
    cdef RouteSet out
    cdef int i, k
    _check(corp)
    solve_routes(state, corp, &out)
    routes = []
    for i in range(out.num_routes):
        hexes = [<int>out.hexes[i][k] for k in range(out.num_hexes[i])]
        routes.append({'train': out.train_type[i], 'revenue': out.route_revenue[i], 'hexes': hexes,
                       'stops': [h for h in hexes if HEX_RC[h] >= 0]})
    return routes


cpdef list route_hexes_py(GameState state, int corp):
    """The hexes on the routes that earn the corp's route max, from the cache."""
    _check(corp)
    route_max(state, corp)
    return [h for h in range(<int>NUM_HEXES) if route_hex(state, corp, h)]


def set_lay_limits(int segments=<int>LAY_SEGMENTS, int routes=<int>SET_ROUTES):
    """``solve_lays``'s limits on a map's segments and a set's routes, which games
    hardly reach, for tests: past them it solves with ``solve_routes_via``."""
    global _MAX_SEGMENTS, _MAX_ROUTES
    assert 0 <= segments <= <int>LAY_SEGMENTS and 0 <= routes <= <int>SET_ROUTES
    _MAX_SEGMENTS, _MAX_ROUTES = segments, routes


cpdef tuple route_hypotheticals_py(GameState state, int corp):
    """The corp's (route max after the next rust, route max with the next
    train), from the cache (``routes_refresh_hypotheticals``)."""
    _check(corp)
    cdef GameState scratch = GameState.from_array(state._array, turn_num_players(state), state.max_players)
    routes_refresh_hypotheticals(state, scratch, corp)
    return (<int>state._data[_corp_slot(corp, CORP_FIELDS.route_after_rust)],
            <int>state._data[_corp_slot(corp, CORP_FIELDS.route_with_next)])


# The solver's arrays are sized with literals: by the largest train limit
# (RouteSet, _Node, _Search), and by NUM_RCS, whose centers fit a 32-bit mask.
assert <int>NUM_RCS == 25 and <int>MAX_ROUTE_HEXES == 104
assert 64 * <int>EDGE_WORDS >= <int>NUM_HEXES * <int>NUM_SIDES
assert <int>ROUTE_HEX_WORDS == 4  # route_max's buffer
assert <int>LAY_SEGMENTS == 64 and <int>MAX_LAYS == 675 and <int>SET_ROUTES == 1000
# _sort_routes counts routes by REVENUE_STEP: every center pays a multiple, and all of them together fit.
_paid = [{TILE_REVENUE[t] for t in range(<int>NUM_SUPPLY_TILES + <int>NUM_HEXES) if TILE_RC[t] != <int>RC_OFFBOARD}
         | {RC_D_REVENUE[v], *(RC_REVENUE[v][p] for p in range(<int>NUM_GAME_PHASES))} for v in range(<int>NUM_RCS)]
assert all(pays % <int>REVENUE_STEP == 0 for center in _paid for pays in center)
assert sum(max(center) for center in _paid) < <int>REVENUE_STEP * <int>REVENUE_STEPS
# routes_refresh_hypotheticals relies on offboard revenues changing only on entering phase 5 (and never dropping).
assert all(
    RC_REVENUE[v][p] == RC_REVENUE[v][0] for v in range(<int>NUM_RCS) for p in range(<int>GAME_PHASE_5)
) and all(
    RC_REVENUE[v][p] == RC_REVENUE[v][<int>GAME_PHASE_5] and RC_REVENUE[v][p] >= RC_REVENUE[v][0]
    for v in range(<int>NUM_RCS) for p in range(<int>GAME_PHASE_5, <int>NUM_GAME_PHASES)
)

# Python mirrors: a bare assignment would be shadowed by the cdef names.
for _name, _member in RouteLimits.__members__.items():
    globals()[_name] = int(_member)
del _name, _member, _paid
