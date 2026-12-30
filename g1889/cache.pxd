"""CACHE: values found again by a key that holds all they depend on.

Each thread has its own caches, one for each ``CacheId``, of CACHE_SETS sets
of CACHE_WAYS entries; a set keeps those last used. A key is compared whole,
so its hash only has to spread them.
"""

from libc.stdint cimport uint64_t

cdef enum CacheId:
    CACHE_OFFERS = 0                # offers.pyx: a corp's best lay
    CACHE_BUILD = 1                 # entities/build.pyx: a map's build distances
    NUM_CACHES = 2

cdef enum:
    CACHE_SETS = 2048
    CACHE_WAYS = 4


# Where the thread's cache ``which`` holds the value of ``key``, and in
# ``found`` whether it is there yet; if not, the caller writes it, before it
# looks for another. Each cache's sizes are always the same, multiples of 8.
cdef void* cache_value(CacheId which, uint64_t hash_, const void* key, size_t key_size, size_t value_size,
                       bint* found) noexcept nogil


cdef inline uint64_t mixed(uint64_t word) noexcept nogil:
    """A hash's step: ``hash_ = mixed(hash_ ^ word)`` for each word of a key."""
    word *= 0x9E3779B97F4A7C15ULL
    return word ^ word >> 32
