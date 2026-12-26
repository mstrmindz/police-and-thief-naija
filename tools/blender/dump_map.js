// Paste in the browser console on shooter.html's menu, or run through a test browser: returns the map's triangles as base64
// Float32 x,y,z triples, for bake_ground.py. Rebake whenever the layout changes.
() => {
    const out = [];
    window.__oshodi.scene.traverse((o) => {
        if (!o.isMesh || o.isSkinnedMesh || !o.castShadow || o.matrixAutoUpdate) return;
        const p = o.geometry.attributes.position, ix = o.geometry.index;
        for (let t = 0; t < ix.count; t += 3) {
            const v = [0, 1, 2].map((k) => ix.getX(t + k));
            if (Math.min(...v.map((i) => p.getY(i))) > 3.5 || v.every((i) => p.getY(i) < 0.17)) continue;
            if (Math.abs(p.getX(v[0])) > 90 || Math.abs(p.getZ(v[0])) > 65) continue;
            for (const i of v) out.push(p.getX(i), p.getY(i), p.getZ(i));
        }
    });
    const u8 = new Uint8Array(new Float32Array(out).buffer);
    let s = '';
    for (let i = 0; i < u8.length; i += 32768) s += String.fromCharCode(...u8.subarray(i, i + 32768));
    return btoa(s);
}
