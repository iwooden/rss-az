#!/usr/bin/env ruby
# frozen_string_literal: true

# The 18xx.games engine for live play of Shikoku 1889 (1889/live-play.md):
# g1889_ruby.py keeps one running, as starting Ruby takes longer than loading a
# game. It reads one JSON request a line on stdin and answers each with a line
# of JSON on stdout:
#
#   {op: sync, game}             {state, players, acting}, or {refused}
#   {op: propose, game, intent}  {action, closing, state}, or {refused}
#
# ``game`` is 18xx.games' JSON of the game, loaded afresh for every request, as
# the site does for every post. ``state`` is the extractor's snapshot
# (g1889_extract_states.rb) without AutoRouter's best. ``propose`` makes the one
# action Ruby needs next for ``intent``, a decision of our engine (the composer's,
# g1889_compose.rb), and applies it as the site would, validating it; ``state``
# is the game after it, before any auto actions. That action is the intent's or,
# with ``closing``, a pass that ends a step our engine is already past.
# ``refused`` says why there is nothing to play; ``error``, in place of any
# answer, is a failure of this program.

require 'json'
require_relative 'g1889_compose'
require_relative 'g1889_extract_states'

module G1889Live
  STATUSES = %w[active finished].freeze

  # Composes only the first action that Ruby needs for an intent.
  class FirstAction < G1889Compose::Composer
    attr_reader :closing

    def initialize(game)
      @doc = { 'created_at' => Time.now.to_i }
      @game = game
      @actions = []
      @action_rounds = []
      @notes = []
      @closing = false
    end

    def compose(intent)
      @intent = intent
      catch(:composed) { apply(intent) }
      @actions.first
    end

    def submit(action)
      super
      throw :composed
    end

    def settle(intent)
      @closing = true
      super
      @closing = false
    end
  end

  module_function

  # Why we can't play this game at all, or nil.
  def unsupported(data)
    settings = data['settings'] || {}
    rules = settings['optional_rules'] || []
    return "the game is #{data['title'].inspect}, not #{G1889Extract::TITLE}" unless data['title'] == G1889Extract::TITLE
    return "our engine doesn't play the optional rules #{rules.join(', ')}" unless rules.empty?
    return "the game is pinned to an older version of the site's engine (#{settings['pin']})" if settings['pin']

    "the game is #{data['status']}" unless STATUSES.include?(data['status'])
  end

  def load(data)
    game = Engine::Game.load(data)
    raise G1889Compose::Rejected, "Ruby can't load the game: #{game.exception.message}" if game.exception

    game
  end

  def snapshot(game)
    G1889Extract::Reader.new(game, G1889Extract.player_ids(game), auto_router: false).snapshot
  end

  def sync(data)
    if (reason = unsupported(data))
      return { 'refused' => reason }
    end

    game = load(data)
    { 'state' => snapshot(game), 'players' => G1889Extract.player_ids(game),
      'acting' => game.finished ? [] : game.active_players_id }
  end

  def propose(data, intent)
    composer = FirstAction.new(load(data))
    action = composer.compose(intent)
    return { 'refused' => 'Ruby asks for no action there' } unless action

    { 'action' => action, 'closing' => composer.closing, 'state' => snapshot(composer.game) }
  end

  def answer(request)
    case request['op']
    when 'sync' then sync(request['game'])
    when 'propose' then propose(request['game'], request['intent'])
    else raise "unknown op #{request['op'].inspect}"
    end
  rescue G1889Compose::Rejected, Engine::GameError => e
    { 'refused' => e.message }
  rescue StandardError => e
    { 'error' => "#{e.class}: #{e.message} (#{e.backtrace.first})" }
  end

  def serve(input, output)
    input.each_line do |line|
      output.puts(JSON.generate(yield(JSON.parse(line))))
      output.flush
    end
  end

  # Serves requests until stdin closes, keeping stdout for the answers alone.
  def main(&handler)
    G1889Extract.load_engine
    output = $stdout.dup
    $stdout.reopen($stderr)
    serve($stdin, output, &(handler || method(:answer)))
  end
end

G1889Live.main if $PROGRAM_NAME == __FILE__
