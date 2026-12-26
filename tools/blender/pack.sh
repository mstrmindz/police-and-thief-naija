#!/bin/sh
# Compresses the built models for the web: pack.sh <build dir> <game models dir>. Needs: npm i @gltf-transform/cli
set -e
for f in "$1"/*.glb; do
  o="$2/$(basename "$f")"
  if [ "$(basename "$f")" = vehicles.glb ]; then
    npx gltf-transform weld "$f" "$o"
    npx gltf-transform simplify "$o" "$o" --ratio 0.25 --error 0.003
    npx gltf-transform meshopt "$o" "$o"
  elif [ "$(basename "$f")" = env.glb ]; then
    npx gltf-transform weld "$f" "$o"
    npx gltf-transform simplify "$o" "$o" --ratio 0.2 --error 0.008
    npx gltf-transform meshopt "$o" "$o"
  elif [ "$(basename "$f")" != guns.glb ]; then
    # Bots are drawn up to eight at a time, twice with shadows: keep the shape, drop triangles the normal map covers
    npx gltf-transform weld "$f" "$o"
    npx gltf-transform simplify "$o" "$o" --ratio 0.6 --error 0.0015
    npx gltf-transform meshopt "$o" "$o"
  else npx gltf-transform meshopt "$f" "$o"; fi
done
