"""CACHE; see cache.pxd."""

from libc.stdint cimport uint64_t
from libc.stdlib cimport abort, calloc
from libc.string cimport memcmp, memcpy


cdef struct _Head:                  # an entry's, before its key and its value
    uint64_t hash
    uint64_t used                   # the thread's clock when it was last asked for; 0 for an empty entry


cdef extern from *:
    """
    static __thread char* _tls_caches[2];  /* NUM_CACHES */
    static __thread unsigned long long _tls_clock;
    static inline char** _get_tls_cache(int which) { return &_tls_caches[which]; }
    static inline unsigned long long _tick(void) { return ++_tls_clock; }
    """
    char** _get_tls_cache(int which) noexcept nogil
    uint64_t _tick() noexcept nogil


cdef void* cache_value(CacheId which, uint64_t hash_, const void* key, size_t key_size, size_t value_size,
                       bint* found) noexcept nogil:
    cdef size_t size = sizeof(_Head) + key_size + value_size
    cdef char** cache = _get_tls_cache(which)
    cdef char* way
    cdef _Head* head
    cdef _Head* oldest = NULL
    cdef int i
    if cache[0] == NULL:
        cache[0] = <char*>calloc(<int>CACHE_SETS * <int>CACHE_WAYS, size)
        if cache[0] == NULL:
            abort()
    way = cache[0] + (hash_ % <int>CACHE_SETS) * <int>CACHE_WAYS * size
    for i in range(<int>CACHE_WAYS):
        head = <_Head*>way
        if head.used and head.hash == hash_ and memcmp(way + sizeof(_Head), key, key_size) == 0:
            head.used = _tick()
            found[0] = True
            return way + sizeof(_Head) + key_size
        if oldest == NULL or head.used < oldest.used:
            oldest = head
        way += size
    oldest.hash, oldest.used = hash_, _tick()
    way = <char*>oldest + sizeof(_Head)
    memcpy(way, key, key_size)
    found[0] = False
    return way + key_size


assert NUM_CACHES == 2
