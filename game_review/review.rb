# frozen_string_literal: true

# backtick_javascript: true

# What the review app changes in the 18xx.games frontend, compiled into its
# bundle by build.sh. Only the /fixture route is left: it shows a game fetched
# from our server, as a hotseat game that lives in the open page alone.

require 'app'

class App
  alias original_render_content render_content

  def render_content
    return original_render_content if @app_route.start_with?('/fixture/')

    `window.location = '/'`
    h(:div)
  end

  # The original also puts the whole game into each entry of the browser's
  # history. Safari allows 64 MB of that in all, a few hundred steps of a game.
  def js_handlers
    %x{
      var self = this
      if (!window.onpopstate) {
        window.onpopstate = function() { self.$store_app_route(Opal.hash({ skip: false })) }
        self.$store_app_route()
      }
      var location = window.location
      if (location.pathname + location.search + location.hash != #{@app_route}) {
        window.history.pushState(null, '', #{@app_route})
      }
    }
  end
end

module GameManager
  # As the original, but not strict, like an imported hotseat game.
  def enter_fixture(path)
    @connection.get("/fixtures/#{path}.json", '') { |data| store(:game_data, data, skip: false) }
  end
end

module Lib
  # There's no server behind the page but for the games themselves.
  class Connection
    alias fetch_from send

    def send(path, method, data, prefix, block)
      fetch_from(path, method, data, prefix, block) if prefix == ''
    end

    def start_message_bus; end
  end

  module Storage
    class << self
      alias store_value []=

      # Tried moves aren't kept: the games would fill the browser's 5 MB.
      def []=(key, value)
        store_value(key, value) unless key.to_s.start_with?('hs_') && value.key?('actions')
      end
    end
  end

  module ProfileLink
    def profile_link(_id, name)
      h(:span, name)
    end
  end
end

module View
  class Navigation
    def render
      h('div#header', [h(:a, { attrs: { href: '/' } }, '‹ All games')])
    end
  end

  class GamePage
    alias original_menu menu

    # Adds the way back to the list, and a review position's question, to the
    # menu, which stays in view when the page scrolls.
    def menu
      vnode = original_menu
      items = [link_item('‹ Games', '/')]
      items << link_item('Question', '#', -> { `toggleQuestion()` }) if `!!document.getElementById('question')`
      `vnode.children[0].children.unshift(...#{items})`
      vnode
    end

    def link_item(text, href, click = nil)
      props = { attrs: { href: href }, style: { textDecoration: 'none' } }
      if click
        props[:attrs][:onclick] = 'return false'
        props[:on] = { click: click }
      end
      h(:li, { style: { float: 'left', margin: '0 0.5rem', listStyle: 'none' } }, [h(:a, props, text)])
    end
  end

  module Game
    class Map
      # Until the user zooms, the map is no wider than the window.
      def map_zoom
        width = (((@cols.size * 1.5) + 0.5) * EDGE_LENGTH) + (2 * GAP)
        Lib::Storage['map_zoom'] || [`document.documentElement.clientWidth` * 0.95 / width, 1].min
      end
    end

    # On a small map the tiles to choose from, and the buttons that confirm one,
    # keep a size for fingers and stay inside the map.
    module SmallMap
      MIN_ZOOM = 0.75

      def hex_center
        [(@tile_selector.x + 50) * @zoom / 2, (@tile_selector.y + 37) * @zoom / 2]
      end
    end

    class TileSelector
      include SmallMap
      alias original_render render

      def render
        return original_render if @zoom >= MIN_ZOOM

        left, top = hex_center
        map = Native(`document.getElementById('map')`)
        reach = DISTANCE * MIN_ZOOM
        @left_col = left < reach
        @right_col = map.clientWidth - left < reach
        @top_row = top < reach
        @bottom_row = map.clientHeight - top < reach
        @zoom = MIN_ZOOM
        original_render
      end
    end

    class TileConfirmation
      include SmallMap
      alias original_render render

      # The original puts the buttons at -68 * @zoom from the hex's center.
      def render
        @zoom = hex_center[1] < 68 ? -@zoom / 2 : 1 if @zoom < MIN_ZOOM
        original_render
      end
    end

    class GameData
      needs :allow_clone, default: false
    end
  end
end
