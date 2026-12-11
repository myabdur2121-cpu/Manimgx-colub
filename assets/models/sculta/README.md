# Sculta-built model assets

Small CAD-exact .glb assets generated with the external tool
[sculta](https://github.com/wrong-nebula/sculta) (GPL-3.0 — used as a tool
only; no sculta code is vendored here). The .glb/.png files are OUR generated
outputs; each model's source recipe sits beside it as `<name>.sculta`.

Regenerate any model (no install needed):

    npx -y sculta-3d eval --strict --out beaker.glb --render beaker.png beaker.sculta

Use in GX:

    from gxturbo import load_model, glassify
    beaker = load_model(".../assets/models/sculta/beaker.glb", size=2.4)[0]
    glassify(beaker, scene)

| model | recipe highlights | verts |
|---|---|---|
| beaker.glb | cyl + shell(0.05, open_top) + remesh(0.07) + smooth(40) | 6,144 |
| gear.glb   | gear(24, m=0.09, h=0.35, bore=0.5) | 640 |

Traps when adding models: see "SCULTA pipeline" in gxturbo/AGENT-GUIDE.md
(no vertical wall subdivision by default → remesh before glassify; list `+`
concat unsupported).

Proof video: gx-upgrade/demo_sculta_chain.mp4 (sculta → load_model →
glassify/make_metal/mirrorize).
