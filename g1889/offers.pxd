"""OFFERS: what the map offers each corp's next track turn, for layout 3's
``track_offers`` slots.

A corp's offer is its best lay on the present map, as if it were to lay now:
with its treasury and trains, in this game phase, with the privates where they
are. What others may do before its turn is left out. The best lay is the one
that adds most to its run with the next train (``route_with_next``'s), then to
its run now, then new centers reached, then the cheaper, then the first in the
action order.

Offers are kept by thread, under everything they depend on: every hex's tile
and tokens, the tiles in supply, the corp's trains, the next train while it has
room, the game phase, SMR and the blocking privates, and whether it can pay. A
state's row holds nothing of them, so copies and changed states are safe.
"""

from libc.stdint cimport int16_t

from g1889.routes.solver cimport Lay, LayMap
from g1889.state cimport GameState

cdef enum:                          # Lay.gain
    NEXT = 0                        # with the next train
    NOW = 1


cdef struct Offer:
    int16_t legal                   # whether the corp has a lay; the rest is 0 without
    int16_t now                     # what the best adds to its run now,
    int16_t next                    # and with the next train
    int16_t cost


# Every corp's offer into ``out`` (NUM_CORPS), nothing for one yet to float.
# Reads the route caches raw, after the extraction's prologue; the scratch
# state is of the state's capacity.
cdef void corp_offers(GameState state, GameState scratch, Offer* out) noexcept nogil

# What each lay adds to ``corp``'s run now and with the next train, its
# ``gain``; and in ``gains``, what it adds in sum to the runs of the other corps:
# those ``player`` is not president of (0 with the next train, 1 now), and
# those they are (2 and 3). ``m`` is the state's ``lay_map``.
cdef void lay_gains(GameState state, GameState scratch, const LayMap* m, int corp, Lay* lays,
                    int count) noexcept nogil
cdef void others_lay_gains(GameState state, GameState scratch, const LayMap* m, int corp, int player,
                           const Lay* lays, int count, int16_t (*gains)[4]) noexcept nogil

cpdef list corp_offers_py(GameState state, bint cached=*)
