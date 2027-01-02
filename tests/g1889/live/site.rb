#!/usr/bin/env ruby
# frozen_string_literal: true

# 18xx.games' side of a live game, for tests/g1889/live/site.py: the engine work
# that routes/game.rb does to start a game and to take a posted action.
#
#   {op: start, game}                   the game's JSON with the fields the site computes
#   {op: post, game, user, action}      {action, fields, user}, or {illegal}
#   {op: auto, game, action}            {auto_actions}: what utils_18xx/expected_auto_actions.rb adds

require_relative '../../../utils_18xx/g1889_live'

module Site
  module_function

  def answer(request)
    case request['op']
    when 'start' then request['game'].merge(fields(Engine::Game.load(request['game'])))
    when 'post' then post(request['game'], request['user'], request['action'])
    when 'auto' then auto(request['game'], request['action'])
    end
  rescue StandardError => e
    { 'error' => "#{e.class}: #{e.message} (#{e.backtrace.first})" }
  end

  # As set_game_state keeps them.
  def fields(engine)
    { 'round' => engine.round.name, 'turn' => engine.turn, 'acting' => engine.active_players_id,
      'status' => engine.finished ? 'finished' : 'active', 'result' => engine.finished ? engine.result : {} }
  end

  def post(game, user, action)
    engine = Engine::Game.load(game)
    owner = engine.get(action['entity_type'], action['entity'])&.player&.id
    engine = engine.process_action(action.merge('user' => user), validate_auto_actions: true)
    return { 'illegal' => engine.exception.message } if engine.exception

    { 'action' => engine.raw_actions.last.to_h, 'fields' => fields(engine), 'user' => owner }
  end

  def auto(game, action)
    engine = Engine::Game.load(game).process_action(action, add_auto_actions: true)
    raise engine.exception if engine.exception

    { 'auto_actions' => engine.raw_actions.last.to_h['auto_actions'] || [] }
  end
end

G1889Live.main { |request| Site.answer(request) } if $PROGRAM_NAME == __FILE__
