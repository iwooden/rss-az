"""MARKET: each corp's market cell and stack stamp, and the global stamp counter.

A cell is (row, column) in ``MARKET_PRICE``; row -1 is unparred. Every
placement takes the next stamp, and a lower stamp sits higher in a stack.
Moves follow Ruby's ``TwoDimensionalMovement`` (rules §6.7, §8.7): a move that
leaves the cell goes to the bottom of the new cell's stack, and one blocked
at an edge leaves the stamp alone. Each row starts at column 0, so left at
column 0 is down, right at a row's end is up, and the corners stay put.
"""

from g1889.state cimport GameState

# A one-cell move: a share sold, the SR's end sold out, a withhold, a payout.
cpdef enum MarketMove:
    MOVE_DOWN = 0
    MOVE_UP = 1
    MOVE_LEFT = 2
    MOVE_RIGHT = 3

cdef int market_row(GameState state, int corp) noexcept nogil
cdef int market_col(GameState state, int corp) noexcept nogil
cdef int market_stamp(GameState state, int corp) noexcept nogil
cdef int market_price(GameState state, int corp) noexcept nogil

# Zones (rules §2.8): yellow shares skip the certificate limit; orange ones
# also skip the 60% holding limit.
cdef int market_type(GameState state, int corp) noexcept nogil
cdef bint market_counts_for_limit(GameState state, int corp) noexcept nogil
cdef bint market_unlimited(GameState state, int corp) noexcept nogil

# Stock price order (rules §6.7, Corporation#sort_order_key).
cdef bint market_precedes(GameState state, int a, int b) noexcept nogil
cdef int market_sort_by_price(GameState state, int mask, int* out) noexcept nogil

# The cell ``steps`` moves of ``move`` from (row, col) reach, as MARKET's moves go.
cdef void market_moved(int row, int col, int move, int steps, int* new_row, int* new_col) noexcept nogil
# The cells below the corp's in its column: how many shares sold one by one
# would lower its price. 0 while it is unparred.
cdef int market_spaces_below(GameState state, int corp) noexcept nogil


cdef class Market:
    cpdef int row(self, GameState state, int corp)
    cpdef int col(self, GameState state, int corp)
    cpdef int stamp(self, GameState state, int corp)
    cpdef int price(self, GameState state, int corp)
    cpdef int spaces_below(self, GameState state, int corp)
    cpdef void set_position(self, GameState state, int corp, int row, int col)
    cpdef int next_stamp(self, GameState state)
    cdef void _move(self, GameState state, int corp, int move) except *
    cpdef void move_down(self, GameState state, int corp)
    cpdef void move_up(self, GameState state, int corp)
    cpdef void move_left(self, GameState state, int corp)
    cpdef void move_right(self, GameState state, int corp)
    cpdef int type(self, GameState state, int corp)
    cpdef bint counts_for_limit(self, GameState state, int corp)
    cpdef bint unlimited(self, GameState state, int corp)
    cpdef tuple order_key(self, GameState state, int corp)
    cpdef list sort_by_price(self, GameState state, int mask)
