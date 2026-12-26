"""Bakes contact shadows for the ground from a map dump: python bake_ground.py <map.f32> <ground.webp>"""
import sys

import bpy
import numpy as np
from PIL import Image, ImageFilter

W, H = 1500, 940   # 10 cm per pixel over 150 x 94 m
v = np.fromfile(sys.argv[1], np.float32).reshape(-1, 3)
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.world = bpy.data.worlds.new('World')
me = bpy.data.meshes.new('map'); me.vertices.add(len(v)); me.vertices.foreach_set('co', np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1).ravel())
n = len(v) // 3; me.loops.add(n * 3); me.loops.foreach_set('vertex_index', np.arange(n * 3, dtype=np.int32)); me.polygons.add(n); me.polygons.foreach_set('loop_start', np.arange(n, dtype=np.int32) * 3); me.update()
sc.collection.objects.link(bpy.data.objects.new('map', me))
g = bpy.data.meshes.new('ground'); g.from_pydata([(-75, -47, .17), (75, -47, .17), (75, 47, .17), (-75, 47, .17)], [], [(0, 1, 2, 3)]); uv = g.uv_layers.new(name='UVMap')
for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))): uv.data[i].uv = c
ob = bpy.data.objects.new('ground', g); sc.collection.objects.link(ob); m = bpy.data.materials.new('g'); m.use_nodes = True; img = bpy.data.images.new('ao', W, H, float_buffer=True)
node = m.node_tree.nodes.new('ShaderNodeTexImage'); node.image = img; m.node_tree.nodes.active = node; g.materials.append(m)
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 48; sc.world.light_settings.distance = 2.2; sc.render.bake.margin = 0
bpy.context.view_layer.objects.active = ob; ob.select_set(True); bpy.ops.object.bake(type='AO')
a = np.array(img.pixels[:], np.float32).reshape(H, W, 4)[::-1, :, 0]
im = Image.fromarray((np.clip(.34 + .66 * a, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.1)); im.convert('RGB').save(sys.argv[2], quality=80); print('ground', n, 'triangles', a.mean())
