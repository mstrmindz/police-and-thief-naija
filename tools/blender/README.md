# Blender models for Oshodi Showdown

`shooter.html` loads the compressed files in `/models`. Editable Blender files are in `source/`.
If a model can't load, the game falls back to its built-in shapes.

**Edit by hand:** open a file in `source/`, change it, export glTF Binary (.glb, +Y up) with the same file name, then run `pack.sh`.
Keep object names (`Body`, `FPArm`, `danfo`, `rifle`, ...), bone names and bone rest positions: the game's animation drives them directly.
Vehicle material names map to materials in `shooter.html`.

**Rebuild from scripts** (overwrites hand edits in the build folder):

    pip install bpy numpy scipy scikit-image pillow
    python build_characters.py police_cap build     # one per variant in sculpt.py
    python build_props.py build                     # guns and vehicles
    python build_env.py build                       # market, shops, street and bridge
    npm i @gltf-transform/cli
    ./pack.sh build ../../models

**Ground shadows:** `models/ground.webp` is baked from the finished map. If the layout in `shooter.html` changes, run
`dump_map.js` in the browser, save the decoded result as `map.f32`, then `python bake_ground.py map.f32 ../../models/ground.webp`.

**The human underneath:** characters are built over MakeHuman's base mesh, face targets and skin weights (`anatomy.py`), which are
released as CC0 (public domain). To rebuild them, `git clone --depth 1 https://github.com/makehumancommunity/makehuman.git`, set
`MAKEHUMAN` to its `makehuman/data` folder and `pip install libigl`. Faces are listed in `FACES` in `sculpt.py`.
