from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from games import get_game
from train.checkpoint import load_checkpoint
from train.config import TrainingConfig
from train.logging import _format_player_range
from train.main import _apply_overrides, _build_parser


V2_PARITY_CHECKPOINT = Path(__file__).with_name("v2_parity") / "checkpoint.pt"


def test_game_defaults_to_rss_and_rejects_unknown_names():
    config = TrainingConfig()
    assert config.game == "rss"
    assert TrainingConfig.from_json(config.to_json()).game == "rss"
    # Checkpoints saved before the field existed are RSS.
    checkpoint = load_checkpoint(V2_PARITY_CHECKPOINT, torch.device("cpu"))
    assert '"game"' not in checkpoint["config_json"]
    assert TrainingConfig.from_json(checkpoint["config_json"]).game == "rss"
    for invalid in ("chess", "RSS", None):
        with pytest.raises(ValueError, match="game must be one of"):
            TrainingConfig(game=invalid)  # type: ignore[arg-type]


def test_v3_behavior_is_explicit_validated_and_serialized():
    assert TrainingConfig().v3_behavior is False
    # Model selection does not silently change engine behavior.
    assert TrainingConfig(model_path="nn/transformer-v3.py").v3_behavior is False
    config = TrainingConfig.from_json('{"v3_behavior": true}')
    assert config.v3_behavior is True
    assert TrainingConfig.from_json(config.to_json()).v3_behavior is True
    for invalid in (1, "true", None):
        with pytest.raises(ValueError, match="v3_behavior must be bool"):
            TrainingConfig(v3_behavior=invalid)  # type: ignore[arg-type]
    for option, expected in (("--v3-behavior", True), ("--no-v3-behavior", False)):
        args = _build_parser().parse_args([option])
        _apply_overrides(config, args)
        assert config.v3_behavior is expected


def test_cross_player_acquisition_config_and_cli_round_trip():
    assert TrainingConfig().acq_same_president is True
    config = TrainingConfig.from_json('{"v3_behavior": true, "acq_same_president": false}')
    assert TrainingConfig.from_json(config.to_json()).acq_same_president is False
    for invalid in (1, "false", None):
        with pytest.raises(ValueError, match="acq_same_president must be bool"):
            TrainingConfig(acq_same_president=invalid)  # type: ignore[arg-type]
    for option, expected in (("--acq-same-president", True), ("--no-acq-same-president", False)):
        args = _build_parser().parse_args([option])
        _apply_overrides(config, args)
        assert config.acq_same_president is expected


def test_engine_options_belong_to_their_game():
    """Each game's engine options keep their defaults in another game's config;
    the 1889 defaults are the self-play flags (1889/engine-design.md §7)."""
    config = TrainingConfig(game="1889")
    assert (
        config.private_sale_same_president, config.train_sale_same_president,
        config.auction_pass_payout_cap, config.auction_no_self_raise,
        config.auction_no_stalling, config.auction_minimum_bids, config.train_price_keep_one,
        config.no_voluntary_bankruptcy,
    ) == (True, True, 1, False, False, False, False, False)
    off = '{"game": "1889", "private_sale_same_president": false, "train_sale_same_president": false, ' \
          '"auction_pass_payout_cap": 0, "auction_no_self_raise": true, "auction_no_stalling": true, ' \
          '"auction_minimum_bids": true, "train_price_keep_one": true, "no_voluntary_bankruptcy": true}'
    config = TrainingConfig.from_json(off)
    assert TrainingConfig.from_json(config.to_json()) == config
    state = get_game(config).new_game(3, 3, 1)
    assert (
        state.private_sale_same_president, state.train_sale_same_president,
        state.auction_pass_payout_cap, state.auction_no_self_raise,
        state.auction_no_stalling, state.auction_minimum_bids, state.train_price_keep_one,
        state.no_voluntary_bankruptcy,
    ) == (False, False, 0, True, True, True, True, True)
    scratch = get_game(config).scratch_state(state, state._array.copy())
    assert (scratch.auction_no_self_raise, scratch.auction_no_stalling, scratch.auction_minimum_bids,
            scratch.train_price_keep_one, scratch.no_voluntary_bankruptcy) == (True, True, True, True, True)
    for game, name, value in (
        ("rss", "auction_pass_payout_cap", 0), ("rss", "train_sale_same_president", False),
        ("rss", "auction_no_self_raise", True), ("rss", "auction_no_stalling", True),
        ("rss", "auction_minimum_bids", True), ("rss", "train_price_keep_one", True),
        ("rss", "no_voluntary_bankruptcy", True),
        ("1889", "v3_behavior", True), ("1889", "max_acq_price_actions", 8),
    ):
        with pytest.raises(ValueError, match=f"{name}: engine options of game"):
            TrainingConfig.from_json(json.dumps({"game": game, name: value}))
    for invalid in (1, "true", None):
        with pytest.raises(ValueError, match="private_sale_same_president must be bool"):
            TrainingConfig(game="1889", private_sale_same_president=invalid)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="auction_no_self_raise must be bool"):
            TrainingConfig(game="1889", auction_no_self_raise=invalid)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="auction_no_stalling must be bool"):
            TrainingConfig(game="1889", auction_no_stalling=invalid)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="auction_minimum_bids must be bool"):
            TrainingConfig(game="1889", auction_minimum_bids=invalid)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="train_price_keep_one must be bool"):
            TrainingConfig(game="1889", train_price_keep_one=invalid)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="no_voluntary_bankruptcy must be bool"):
            TrainingConfig(game="1889", no_voluntary_bankruptcy=invalid)  # type: ignore[arg-type]
    for invalid in (-1, True, 1.0, "1"):
        with pytest.raises(ValueError, match="auction_pass_payout_cap must be an integer"):
            TrainingConfig(game="1889", auction_pass_payout_cap=invalid)  # type: ignore[arg-type]


def test_legacy_num_players_config_validates_with_effective_single_range() -> None:
    config = TrainingConfig.from_json('{"num_players": 3}')

    assert config.num_players == 3
    assert config.min_players == 0
    assert config.max_players == 0
    assert config.effective_min_players == 3
    assert config.effective_max_players == 3
    assert not config.is_mixed_player_training
    assert list(config.iter_player_counts()) == [3]


def test_acquisition_price_cap_config_and_cli_round_trip():
    config = TrainingConfig.from_json('{"max_acq_price_actions": 8}')
    assert TrainingConfig.from_json(config.to_json()).max_acq_price_actions == 8
    # An engine option: self-play states carry it, not the search config.
    assert get_game(config).new_game(3, 3, 1).max_acq_price_actions == 8
    for invalid in (-2, 9, 52, True, 8.0, "8"):
        with pytest.raises(ValueError, match="max_acq_price_actions"):
            TrainingConfig(max_acq_price_actions=invalid)  # type: ignore[arg-type]
    args = _build_parser().parse_args(["--max-acq-price-actions", "0"])
    _apply_overrides(config, args)
    assert config.max_acq_price_actions == 0


def test_mixed_player_config_validates_with_effective_range() -> None:
    config = TrainingConfig(num_players=0, min_players=3, max_players=5)

    assert config.effective_min_players == 3
    assert config.effective_max_players == 5
    assert config.is_mixed_player_training
    assert list(config.iter_player_counts()) == [3, 4, 5]


def test_startup_player_logging_formats_single_and_mixed_ranges() -> None:
    assert _format_player_range(TrainingConfig(num_players=3)) == "3"
    assert (
        _format_player_range(
            TrainingConfig(num_players=0, min_players=3, max_players=5)
        )
        == "3-5"
    )


def test_training_config_rejects_all_zero_player_counts() -> None:
    with pytest.raises(ValueError, match="num_players or both min_players and max_players"):
        TrainingConfig(num_players=0, min_players=0, max_players=0)


def test_training_config_rejects_mutually_exclusive_player_modes() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        TrainingConfig(num_players=3, min_players=3, max_players=5)


@pytest.mark.parametrize(
    "min_players,max_players",
    [
        (3, 0),
        (0, 5),
    ],
)
def test_training_config_rejects_partial_player_ranges(
    min_players: int,
    max_players: int,
) -> None:
    with pytest.raises(ValueError, match="both be set"):
        TrainingConfig(
            num_players=0,
            min_players=min_players,
            max_players=max_players,
        )


@pytest.mark.parametrize(
    "min_players,max_players,match",
    [
        (2, 5, "min_players"),
        (3, 6, "max_players"),
        (5, 5, "min_players must be < max_players"),
        (5, 3, "min_players must be < max_players"),
    ],
)
def test_training_config_rejects_invalid_player_ranges(
    min_players: int,
    max_players: int,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        TrainingConfig(
            num_players=0,
            min_players=min_players,
            max_players=max_players,
        )


def test_to_mcts_config_requires_actual_num_players_in_mixed_mode() -> None:
    config = TrainingConfig(num_players=0, min_players=3, max_players=5)

    with pytest.raises(ValueError, match="num_players must be passed"):
        config.to_mcts_config()

    mcts_config = config.to_mcts_config(num_players=4)

    assert mcts_config.num_players == 4


def test_to_mcts_config_carries_nonfinite_check_flag() -> None:
    config = TrainingConfig(check_nonfinite_mcts=False)

    mcts_config = config.to_mcts_config()

    assert mcts_config.check_nonfinite is False


def test_fpu_reduction_and_min_real_sims_config_validation_and_forwarding() -> None:
    default = TrainingConfig()
    assert default.fpu_reduction == 0.0
    assert default.fpu_reduction_root == 0.0
    assert default.min_real_sims_fraction == 0.0

    config = TrainingConfig(
        fpu_reduction=0.25,
        fpu_reduction_root=0.1,
        min_real_sims_fraction=0.5,
    )
    round_tripped = TrainingConfig.from_json(config.to_json())
    assert round_tripped.fpu_reduction == pytest.approx(0.25)
    assert round_tripped.fpu_reduction_root == pytest.approx(0.1)
    assert round_tripped.min_real_sims_fraction == pytest.approx(0.5)

    mcts_cfg = round_tripped.to_mcts_config()
    assert mcts_cfg.fpu_reduction == pytest.approx(0.25)
    assert mcts_cfg.fpu_reduction_root == pytest.approx(0.1)
    assert mcts_cfg.min_real_sims_fraction == pytest.approx(0.5)

    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="fpu_reduction"):
            TrainingConfig(fpu_reduction=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="fpu_reduction_root"):
            TrainingConfig(fpu_reduction_root=bad)  # type: ignore[arg-type]
    for bad in (-0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="min_real_sims_fraction"):
            TrainingConfig(min_real_sims_fraction=bad)  # type: ignore[arg-type]


def test_to_mcts_config_rejects_actual_num_players_outside_configured_range() -> None:
    config = TrainingConfig(num_players=0, min_players=3, max_players=5)

    with pytest.raises(ValueError, match="configured player range"):
        config.to_mcts_config(num_players=2)


def test_cli_overrides_mixed_player_range() -> None:
    parser = _build_parser()
    args = parser.parse_args([
        "--num-players", "0",
        "--min-players", "3",
        "--max-players", "5",
    ])
    config = TrainingConfig()

    _apply_overrides(config, args)
    config.validate()

    assert config.num_players == 0
    assert config.min_players == 3
    assert config.max_players == 5
    assert config.is_mixed_player_training


def test_cli_can_disable_mcts_nonfinite_checks() -> None:
    parser = _build_parser()
    args = parser.parse_args(["--no-check-nonfinite-mcts"])
    config = TrainingConfig()

    _apply_overrides(config, args)
    config.validate()

    assert config.check_nonfinite_mcts is False


def test_playout_cap_config_validation_json_and_cli() -> None:
    default = TrainingConfig()
    assert default.playout_cap_full_prob == 1.0
    assert default.playout_cap_fast_ratio == 0.2
    assert default.playout_cap_fast_sims == 0

    cfg = TrainingConfig(
        playout_cap_full_prob=0.25,
        playout_cap_fast_ratio=0.15,
        playout_cap_fast_sims=50,
    )
    rt = TrainingConfig.from_json(cfg.to_json())
    assert rt.playout_cap_full_prob == pytest.approx(0.25)
    assert rt.playout_cap_fast_ratio == pytest.approx(0.15)
    assert rt.playout_cap_fast_sims == 50

    # CLI overrides round-trip
    parser = _build_parser()
    args = parser.parse_args([
        "--playout-cap-full-prob", "0.3",
        "--playout-cap-fast-ratio", "0.25",
        "--playout-cap-fast-sims", "16",
    ])
    cli_cfg = TrainingConfig()
    _apply_overrides(cli_cfg, args)
    cli_cfg.validate()
    assert cli_cfg.playout_cap_full_prob == pytest.approx(0.3)
    assert cli_cfg.playout_cap_fast_ratio == pytest.approx(0.25)
    assert cli_cfg.playout_cap_fast_sims == 16

    for bad in (0.0, -0.1, 1.1, float("nan"), float("inf"), True, False, "0.5"):
        with pytest.raises(ValueError, match="playout_cap_full_prob"):
            TrainingConfig(playout_cap_full_prob=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="playout_cap_fast_ratio"):
            TrainingConfig(playout_cap_fast_ratio=bad)  # type: ignore[arg-type]

    for bad in (-1, True, False, 1.5, "10"):
        with pytest.raises(ValueError, match="playout_cap_fast_sims"):
            TrainingConfig(playout_cap_fast_sims=bad)  # type: ignore[arg-type]


def test_td_lambda_config_validation_schedule_json_and_cli() -> None:
    default = TrainingConfig()
    assert default.td_lambda_initial == 1.0
    assert default.td_lambda_final == 1.0
    assert default.td_lambda_start_epoch == 10
    assert default.td_lambda_end_epoch == 200
    assert default.compute_epoch_config(0).td_lambda == 1.0
    assert default.compute_epoch_config(500).td_lambda == 1.0

    # Linear schedule before start, during ramp, and at/after end.
    cfg = TrainingConfig(
        td_lambda_initial=1.0,
        td_lambda_final=0.6,
        td_lambda_start_epoch=10,
        td_lambda_end_epoch=50,
    )
    assert [cfg.compute_epoch_config(e).td_lambda for e in (0, 9, 10, 30, 50, 100)] == pytest.approx(
        [1.0, 1.0, 1.0, 0.8, 0.6, 0.6]
    )

    # Step jump when start == end.
    step_cfg = TrainingConfig(
        td_lambda_initial=1.0,
        td_lambda_final=0.7,
        td_lambda_start_epoch=15,
        td_lambda_end_epoch=15,
    )
    assert step_cfg.compute_epoch_config(14).td_lambda == pytest.approx(1.0)
    assert step_cfg.compute_epoch_config(15).td_lambda == pytest.approx(0.7)

    # JSON round-trip.
    rt = TrainingConfig.from_json(cfg.to_json())
    assert rt.td_lambda_initial == pytest.approx(1.0)
    assert rt.td_lambda_final == pytest.approx(0.6)
    assert rt.td_lambda_start_epoch == 10
    assert rt.td_lambda_end_epoch == 50

    # CLI overrides round-trip.
    parser = _build_parser()
    args = parser.parse_args([
        "--td-lambda-initial", "0.95",
        "--td-lambda-final", "0.75",
        "--td-lambda-start-epoch", "5",
        "--td-lambda-end-epoch", "100",
    ])
    cli_cfg = TrainingConfig()
    _apply_overrides(cli_cfg, args)
    cli_cfg.validate()
    assert cli_cfg.td_lambda_initial == pytest.approx(0.95)
    assert cli_cfg.td_lambda_final == pytest.approx(0.75)
    assert cli_cfg.td_lambda_start_epoch == 5
    assert cli_cfg.td_lambda_end_epoch == 100

    # Validation errors.
    for bad in (-0.1, 1.1, float("nan"), float("inf"), True, False, "0.5"):
        with pytest.raises(ValueError, match="td_lambda_initial"):
            TrainingConfig(td_lambda_initial=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="td_lambda_final"):
            TrainingConfig(td_lambda_final=bad)  # type: ignore[arg-type]
    for bad in (-1, True, False, 1.5, "10"):
        with pytest.raises(ValueError, match="td_lambda_start_epoch"):
            TrainingConfig(td_lambda_start_epoch=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="td_lambda_end_epoch"):
            TrainingConfig(td_lambda_end_epoch=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="td_lambda_end_epoch"):
        TrainingConfig(
            td_lambda_initial=1.0,
            td_lambda_final=0.8,
            td_lambda_start_epoch=50,
            td_lambda_end_epoch=10,
        )
    # When initial == final, start > end is harmless and allowed.
    const_cfg = TrainingConfig(
        td_lambda_initial=0.8,
        td_lambda_final=0.8,
        td_lambda_start_epoch=50,
        td_lambda_end_epoch=10,
    )
    assert const_cfg.compute_epoch_config(0).td_lambda == pytest.approx(0.8)


def test_human_start_fractions_config_validation_and_json() -> None:
    default = TrainingConfig(num_players=0, min_players=3, max_players=5)
    assert default.human_start_fractions is None
    assert default.human_start_fraction_map() == {3: 0.0, 4: 0.0, 5: 0.0}

    cfg = TrainingConfig(
        game="1889",
        num_players=0,
        min_players=3,
        max_players=5,
        start_positions_path="g1889/data/human_starts.npz",
        human_start_fractions=[0.25, 0.25, 0.10],
    )
    assert cfg.human_start_fraction_for(3) == pytest.approx(0.25)
    assert cfg.human_start_fraction_for(4) == pytest.approx(0.25)
    assert cfg.human_start_fraction_for(5) == pytest.approx(0.10)
    assert cfg.human_start_fraction_map() == {
        3: pytest.approx(0.25),
        4: pytest.approx(0.25),
        5: pytest.approx(0.10),
    }
    rt = TrainingConfig.from_json(cfg.to_json())
    assert rt.human_start_fractions == pytest.approx([0.25, 0.25, 0.10])

    # All-zero list does not require start_positions_path.
    zero_cfg = TrainingConfig(
        num_players=0, min_players=3, max_players=5,
        human_start_fractions=[0.0, 0.0, 0.0],
    )
    assert zero_cfg.human_start_fraction_map() == {3: 0.0, 4: 0.0, 5: 0.0}

    with pytest.raises(ValueError, match="requires start_positions_path"):
        TrainingConfig(
            num_players=0, min_players=3, max_players=5,
            human_start_fractions=[0.25, 0.0, 0.1],
        )
    with pytest.raises(ValueError, match="list of 3 floats"):
        TrainingConfig(
            num_players=0, min_players=3, max_players=5,
            start_positions_path="x.npz",
            human_start_fractions=[0.25, 0.25],
        )
    for bad in (-0.1, 1.5, float("nan"), True, "0.2"):
        with pytest.raises(ValueError, match="human_start_fractions entries"):
            TrainingConfig(
                num_players=0, min_players=3, max_players=5,
                start_positions_path="x.npz",
                human_start_fractions=[0.25, bad, 0.1],  # type: ignore[list-item]
            )


def test_value_head_lr_scale_aux_nw_and_terminal_margin_scale_validation() -> None:
    default = TrainingConfig()
    assert default.value_head_lr_scale == 1.0
    assert default.aux_nw_loss_weight == 0.0
    assert default.terminal_margin_scale == 0.0

    cfg = TrainingConfig(
        value_head_lr_scale=0.25,
        aux_nw_loss_weight=0.2,
        terminal_margin_scale=0.25,
    )
    rt = TrainingConfig.from_json(cfg.to_json())
    assert rt.value_head_lr_scale == pytest.approx(0.25)
    assert rt.aux_nw_loss_weight == pytest.approx(0.2)
    assert rt.terminal_margin_scale == pytest.approx(0.25)

    for bad in (0.0, -0.5, float("nan"), float("inf"), True, "0.25"):
        with pytest.raises(ValueError, match="value_head_lr_scale"):
            TrainingConfig(value_head_lr_scale=bad)  # type: ignore[arg-type]
    for bad in (-0.1, float("nan"), float("inf"), True, "0.2"):
        with pytest.raises(ValueError, match="aux_nw_loss_weight"):
            TrainingConfig(aux_nw_loss_weight=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="terminal_margin_scale"):
            TrainingConfig(terminal_margin_scale=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["1889-v2b.json", "1889-v2b-smoke.json"])
def test_1889_v2b_configs_load_and_validate(name: str) -> None:
    path = Path("train_configs") / name
    config = TrainingConfig.from_json(path.read_text())
    assert config.game == "1889"
    assert config.model_path == "nn/transformer-1889-v2.py"
    assert (
        config.private_sale_same_president,
        config.train_sale_same_president,
        config.auction_pass_payout_cap,
        config.auction_no_self_raise,
        config.no_voluntary_bankruptcy,
    ) == (True, True, 1, True, True)
    assert config.policy_target_pruning == "forced"
    assert config.forced_playouts_k == pytest.approx(2.0)
    assert config.fpu_reduction == pytest.approx(0.2)
    assert config.fpu_reduction_root == pytest.approx(0.0)
    assert config.min_real_sims_fraction == pytest.approx(0.5)
    assert config.playout_cap_full_prob < 1.0
    assert config.check_nonfinite_mcts is False
    assert config.td_lambda_final < 1.0
    assert config.value_head_lr_scale == pytest.approx(0.25)
    assert config.aux_nw_loss_weight == pytest.approx(0.25)
    assert config.terminal_margin_scale == pytest.approx(0.25)
    assert config.start_positions_path == "g1889/data/human_starts_v2b.npz"
    assert config.human_start_fractions is not None and len(config.human_start_fractions) == 3
    run_name = name.removesuffix(".json")
    assert config.checkpoint_dir == f"checkpoints/{run_name}"
    assert config.tensorboard_dir == f"runs/{run_name}"
    if Path(config.start_positions_path).exists():
        game = get_game(config)
        assert game.load_start_positions is not None
        starts = game.load_start_positions(config.start_positions_path)
        assert len(starts.rows) > 0
        assert int(starts.start_moves.min()) >= 20

