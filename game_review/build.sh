#!/usr/bin/env bash
# Compiles the 18xx.games frontend for 1889, with our changes in review.rb, into
# build/public. Works on a copy of submodules/18xx, in the 18xx Docker image (its
# Ruby gems and esbuild), without network. Downloads the font and normalize.css once.
set -euo pipefail
cd "$(dirname "$0")"

image=${IMAGE:-18xx_rack:dev}
source=../submodules/18xx
npm=https://cdn.jsdelivr.net/npm

rm -rf build/src build/new
mkdir -p build/src/public/assets build/new/{assets,icons,logos} build/vendor

for file in normalize.css@8.0.1/normalize.css \
            @fontsource/lato@5.2.7/files/lato-latin-{300,400,700}-normal.woff2; do
  target=build/vendor/$(basename "$file")
  [ -s "$target" ] || { curl -fsSL "$npm/$file" -o "$target.part" && mv "$target.part" "$target"; }
done

tar -C "$source" -cf - assets lib | tar -C build/src -xf -
# Of the games, only 1889: the metadata of the others would add to the bundle.
find build/src/lib/engine/game -maxdepth 1 -name 'g_*' ! -name 'g_1889*' -exec rm -rf {} +
cp review.rb build/src/assets/app/

# The container gets the CPUs this script may use, so `taskset` works as usual.
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --cpuset-cpus "$(taskset -cp $$ | sed 's/.*: //')" \
  -v "$PWD/build/src:/build" -w /build -e BUNDLE_GEMFILE=/18xx/Gemfile "$image" bash -euc '
    ruby -r ./lib/assets -e "Assets.new(cache: false).combine([%q(1889)])" >compile.log
    cd public/assets
    { cat deps.js; echo; cat main.js; echo; cat g_1889.js; echo; echo "Opal.load(\"review\")"; } >all.js
    esbuild all.js --minify --log-level=error --target=es2019 --outfile=review.js'

cp build/src/public/assets/review.js build/vendor/* "$source/public/assets/main.css" build/new/assets/
cp "$source"/public/icons/*.svg build/new/icons/
cp -r "$source/public/logos/1889" build/new/logos/
cp -r "$source"/public/{images,favicon.ico,apple-touch-icon.png} "$source/LICENSE" build/new/
git -C "$source" rev-parse HEAD >build/new/SOURCE

rm -rf build/public build/src
mv build/new build/public
echo "Built $(du -h build/public/assets/review.js | cut -f1) review.js from 18xx $(cut -c-9 build/public/SOURCE)"
