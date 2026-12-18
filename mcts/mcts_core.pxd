"""Declarations for MCTS hot-path functions."""

cdef (int, int) _select_child_impl(
    const int[:] legal_actions, const float[:] priors,
    const int[:] visit_counts, const int[:] in_flight_counts,
    const float[:, :] value_sums,
    int active_player_id, int parent_visit_count, int parent_in_flight,
    float c_puct, float forced_k,
    float parent_q, float fpu_reduction,
) noexcept nogil

cdef void _backup_node(
    float[:] value_sum, float[:, :] value_sums,
    const int[:] visit_counts, int array_idx,
    const float[:] values, int num_players,
) noexcept nogil

cdef void _virtual_backup_node(
    float[:] value_sum, float[:, :] value_sums,
    int[:] visit_counts, int array_idx,
    const float[:] child_q, int num_players,
) noexcept nogil

cdef bint _all_col0_neg_inf(const float[:, :] value_sums) noexcept nogil
