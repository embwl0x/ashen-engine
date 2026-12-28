"""Ashen Engine in Unreal Editor 5. In Content/Python, with Python Editor Script, Interchange, glTF Exporter and Procedural Mesh Component enabled.
    import ashen
    link = ashen.link("/path/to/the/link")
Work in the new Ashen folder in the Outliner. What lies in it belongs to both programs. link.through takes a camera actor, link.look is Ashen's picture.
In a commandlet use link = ashen.Link(folder) and call link.tick() to open and between edits. Finish with link.leave().

Copyright 2026 the makers of Ashen Engine. Apache License 2.0."""
from bisect import bisect_right
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import unreal as ue

SIDE, LIGHT, FULL = "unreal", "KHR_lights_punctual", 683.     # a GLB counts candela and lux, now.json counts them in 683s
TRS = {"translation": "move", "rotation": "turn", "scale": "size"}
PBR = {"baseColorFactor": "color", "roughnessFactor": "rough", "metallicFactor": "metal"}
MAT = ue.MaterialEditingLibrary
KINDS = ue.StaticMeshActor, ue.CameraActor, ue.PointLight, ue.SpotLight, ue.DirectionalLight


def read(file):
    with file.open("rb") as f:
        magic, version, size, n, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, kind) != (b"glTF", 2, b"JSON"): raise ValueError(f"Not a GLB: {file}")
        doc = json.loads(f.read(n)); f.read(8)
        return doc, f.read()


def write(file, doc, data):
    text = json.dumps(doc, separators=(",", ":")).encode(); text += b" "*(-len(text) % 4)
    with file.open("wb") as f:
        f.write(struct.pack("<4sIII4s", b"glTF", 2, 28+len(text)+len(data), len(text), b"JSON")); f.write(text)
        f.write(struct.pack("<I4s", len(data), b"BIN\0")); f.write(data)


def apart(a, b, by=1e-5):
    by *= max(1, *(abs(x)*.02 for x in a))
    return max(abs(x-y) for x, y in zip(a, b)) > by and (len(a) != 4 or max(abs(x+y) for x, y in zip(a, b)) > by)


def alive(a):
    try: return ue.SystemLibrary.is_valid(a)
    except TypeError: return False                              # what was thrown away for good can no longer be asked


def rgb(c): return [c.r, c.g, c.b]


def lens(a): return a.get_component_by_class(ue.CameraComponent)


def lamp(a): return a.get_component_by_class(ue.LightComponent)


def aimed(a): return isinstance(a, (ue.CameraActor, ue.Light))


def turn(q, parent, child, sign=1):
    """Exchange Y and Z (a reflection). A camera or lamp looks down -Z in the file and along +X here."""
    x, y, z, w = q; h = math.sqrt(.5)
    if parent: x, y, z, w = (x-sign*y)*h, (y+sign*x)*h, (z+sign*w)*h, (w-sign*z)*h
    if child: x, y, z, w = (x-sign*y)*h, (y+sign*x)*h, (z-sign*w)*h, (w+sign*z)*h
    return x, y, z, w


def strength(c):
    v = c.get_editor_property("intensity")
    if isinstance(c, ue.DirectionalLightComponent): return v
    unit = c.get_editor_property("intensity_units")
    if unit == ue.LightUnits.CANDELAS: return v
    if unit == ue.LightUnits.UNITLESS: return v/16
    if unit == ue.LightUnits.LUMENS:
        cone = math.cos(math.radians(c.get_editor_property("outer_cone_angle"))) if isinstance(c, ue.SpotLightComponent) else -1
        return v/(2*math.pi*(1-cone))
    return 2**v/8


def where(a, world=False):
    root = a.root_component; parent = not world and aimed(a.get_attach_parent_actor())
    p = a.get_actor_location() if world else root.get_editor_property("relative_location")
    r = (a.get_actor_rotation() if world else root.get_editor_property("relative_rotation")).quaternion()
    s = a.get_actor_scale3d() if world else root.get_editor_property("relative_scale3d")
    x, y, z, w = turn((r.x, r.y, r.z, r.w), parent, aimed(a), -1)
    q = dict(move=[p.y/100, p.z/100, -p.x/100] if parent else [p.x/100, p.z/100, p.y/100], turn=[-x, -z, -y, w])
    if isinstance(a, ue.CameraActor):
        c = lens(a); q["fov"] = [2*math.atan(math.tan(math.radians(c.get_editor_property("field_of_view"))/2)/c.get_editor_property("aspect_ratio"))]
    elif isinstance(a, ue.Light):
        c = lamp(a); q.update(power=[strength(c)/FULL], hue=rgb(c.get_light_color()))
    else: q["size"] = [s.y, s.z, s.x] if parent else [s.x, s.z, s.y]
    return q


def place(a, q):
    root = a.root_component; parent = aimed(a.get_attach_parent_actor())
    if "move" in q:
        x, y, z = (v*100 for v in q["move"]); root.set_relative_location(ue.Vector(-z, x, y) if parent else ue.Vector(x, z, y), False, True)
    if "turn" in q:
        x, y, z, w = q["turn"]; root.set_relative_rotation(ue.Quat(*turn((-x, -z, -y, w), parent, aimed(a))).rotator(), False, True)
    if "size" in q:
        x, y, z = q["size"]; root.set_relative_scale3d(ue.Vector(z, x, y) if parent else ue.Vector(x, z, y))
    if "fov" in q:
        c = lens(a); c.set_field_of_view(math.degrees(2*math.atan(math.tan(q["fov"][0]/2)*c.get_editor_property("aspect_ratio"))))
    if "power" in q:
        c = lamp(a)
        if not isinstance(c, ue.DirectionalLightComponent): c.set_editor_property("intensity_units", ue.LightUnits.CANDELAS)
        c.set_intensity(q["power"][0]*FULL)
    if "hue" in q: lamp(a).set_light_color(ue.LinearColor(*q["hue"], 1.), True)


def painted(m):
    return dict(color=rgb(MAT.get_material_instance_vector_parameter_value(m, "color")), **{w: [MAT.get_material_instance_scalar_parameter_value(m, w)] for w in ("rough", "metal")})


def paint(m, q):
    for w, v in q.items():
        if w == "color": MAT.set_material_instance_vector_parameter_value(m, w, ue.LinearColor(*v[:3], 1.))
        else: MAT.set_material_instance_scalar_parameter_value(m, w, v[0])
    MAT.update_material_instance(m)


def task(file, path):
    t = ue.AssetImportTask()
    for k, v in dict(filename=str(file), destination_path=path, automated=True, replace_existing=False, save=False).items(): t.set_editor_property(k, v)
    return t


def paints(tools, path, doc, images):
    """Our own parameters. Nothing written to a material that happened to be in the project."""
    parents = {}; out = []
    for i, row in enumerate(doc.get("materials", ())):
        p = row["pbrMetallicRoughness"]; maps = tuple(images[doc["textures"][p[w]["index"]]["source"]] if w in p else None for w in ("baseColorTexture", "metallicRoughnessTexture"))
        if maps not in parents:
            m = parents[maps] = tools.create_asset(f"Surface{len(parents)}", path, ue.Material, ue.MaterialFactoryNew()); m.set_editor_property("two_sided", True)
            for j, (word, prop) in enumerate((("color", ue.MaterialProperty.MP_BASE_COLOR), ("rough", ue.MaterialProperty.MP_ROUGHNESS), ("metal", ue.MaterialProperty.MP_METALLIC))):
                v = MAT.create_material_expression(m, ue.MaterialExpressionScalarParameter if j else ue.MaterialExpressionVectorParameter, -600, j*500); v.set_editor_property("parameter_name", word)
                if texture := maps[int(j > 0)]:
                    t = MAT.create_material_expression(m, ue.MaterialExpressionTextureSample, -600, j*500+180); t.set_editor_property("texture", texture)
                    if j: t.set_editor_property("sampler_type", ue.MaterialSamplerType.SAMPLERTYPE_MASKS)
                    product = MAT.create_material_expression(m, ue.MaterialExpressionMultiply, -250, j*500)
                    MAT.connect_material_expressions(v, "", product, "A"); MAT.connect_material_expressions(t, ("RGB", "G", "B")[j], product, "B"); v = product
                MAT.connect_material_property(v, "", prop)
            MAT.recompile_material(m)
        m = tools.create_asset(f"Paint{i}", path, ue.MaterialInstanceConstant, ue.MaterialInstanceConstantFactoryNew()); MAT.set_material_instance_parent(m, parents[maps])
        paint(m, dict(color=p["baseColorFactor"][:3], rough=[p["roughnessFactor"]], metal=[p["metallicFactor"]])); out.append(m)
    return out


def assets(folder, file, doc, data):
    """Interchange gets one identity node per mesh. The original tree, names, extras and animation stay with us."""
    path = "/Game/Ashen/W"+uuid4().hex; tools = ue.AssetToolsHelpers.get_asset_tools()
    meshes = []; slots = []; images = {}; sky = file.with_suffix(".hdr")
    for i, mesh in enumerate(doc.get("meshes", ())):
        pieces = []
        for j, p in enumerate(mesh["primitives"]):
            if j == len(slots): slots.append({"name": f"Slot{j}X"})
            pieces.append(dict(indices=p["indices"], attributes={k: v for k, v in p["attributes"].items() if not k.startswith(("JOINTS_", "WEIGHTS_"))}, material=j))
        meshes.append(dict(name=f"AshMesh{i}X", primitives=pieces))
    with TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp); source = tmp/("AshMesh0X.glb" if len(meshes) == 1 else "Shapes.glb"); nodes = [dict(name=m["name"], mesh=i) for i, m in enumerate(meshes)]
        write(source, {**{k: doc[k] for k in ("asset", "buffers", "bufferViews", "accessors")}, "meshes": meshes, "nodes": nodes, "materials": slots, "scene": 0, "scenes": [dict(nodes=list(range(len(nodes))))]}, data)
        shapes = task(source, path); tasks = [shapes]; air = task(sky, path) if sky.is_file() else None
        for m in doc.get("materials", ()):
            p = m["pbrMetallicRoughness"]
            for w in ("baseColorTexture", "metallicRoughnessTexture"):
                if w not in p: continue
                i = doc["textures"][p[w]["index"]]["source"]
                if i in images: continue
                q = doc["images"][i]; b = doc["bufferViews"][q["bufferView"]]; start = b.get("byteOffset", 0); suffix = "png" if q["mimeType"] == "image/png" else "jpg"; image = tmp/f"Map{i}.{suffix}"
                image.write_bytes(data[start:start+b["byteLength"]]); images[i] = task(image, path), w; tasks.append(images[i][0])
        tools.import_asset_tasks(tasks+([air] if air else []))
        got = {int(re.search(r"AshMesh(\d+)X", m.get_name())[1]): m for m in shapes.get_objects() if isinstance(m, ue.StaticMesh)}
        if len(got) != len(meshes): raise ValueError("Interchange did not give each mesh its own asset")
        for i, (t, w) in images.items():
            im = images[i] = t.get_objects()[0]
            if not im.get_path_name().startswith(path+"/"): raise ValueError("Interchange reused a texture outside the link")
            if w == "metallicRoughnessTexture": im.set_editor_property("srgb", False); im.set_editor_property("compression_settings", ue.TextureCompressionSettings.TC_MASKS)
        return got, paints(tools, path, doc, images), air.get_objects()[0] if air else None


def surface(m):
    """A dent need not change the bounds or the number of faces. Compare Unreal arrays, never walk the vertices in Python."""
    return tuple(ue.ProceduralMeshLibrary.get_section_from_static_mesh(m, 0, j)[:2] for j in range(m.get_num_sections(0)))


def shape(a):
    if isinstance(a, ue.StaticMeshActor):
        c = a.get_component_by_class(ue.StaticMeshComponent); m = c.get_editor_property("static_mesh")
        if m: return m, tuple(c.get_materials())
    if isinstance(a, ue.SpotLight):
        c = lamp(a); return c.get_editor_property("inner_cone_angle"), c.get_editor_property("outer_cone_angle")
    return ()


def append(doc, data, file, asset):
    """Export just this asset. No world export, selection changes or matching by actor label."""
    options = ue.GLTFExportOptions(); options.set_editor_property("export_uniform_scale", .01); options.set_editor_property("bake_material_inputs", ue.GLTFMaterialBakeMode.DISABLED)
    ue.GLTFExporter.export_to_gltf(asset, str(file), options, set())
    other, raw = read(file); file.unlink()
    for v in other.get("bufferViews", ()): v["byteOffset"] = len(data)+v.get("byteOffset", 0)
    data.extend(raw); doc["buffers"][0]["byteLength"] = len(data)
    for key, rows, field in (("bufferViews", "accessors", "bufferView"), ("bufferViews", "images", "bufferView"), ("images", "textures", "source"), ("samplers", "textures", "sampler")):
        for v in other.get(rows, ()):
            if field in v: v[field] += len(doc.get(key, ()))
    for m in other.get("materials", ()):
        for group in (m, m.get("pbrMetallicRoughness", {}), *m.get("extensions", {}).values()):
            for k, v in group.items():
                if k.endswith("Texture"): v["index"] += len(doc.get("textures", ()))
    for mesh in other.get("meshes", ()):
        for p in mesh["primitives"]:
            for k in p["attributes"]: p["attributes"][k] += len(doc["accessors"])
            if "indices" in p: p["indices"] += len(doc["accessors"])
            if "material" in p: p["material"] += len(doc.get("materials", ()))
    for k in ("bufferViews", "accessors", "images", "textures", "samplers", "materials", "meshes"):
        if other.get(k): doc.setdefault(k, []).extend(other[k])
    for ext in other.get("extensionsUsed", ()):
        if ext not in doc.setdefault("extensionsUsed", []): doc["extensionsUsed"].append(ext)
    return other


def light(row): return row.get("extensions", {}).get(LIGHT, {}).get("light")


def record(doc, row, a, q):
    for k, w in TRS.items():
        if w in q: row[k] = q[w]
    if "fov" in q:
        eyes = doc.setdefault("cameras", [])
        if "camera" not in row: row["camera"] = len(eyes); eyes.append(dict(type="perspective", perspective=dict(znear=.05)))
        eyes[row["camera"]]["perspective"].update(yfov=q["fov"][0], aspectRatio=lens(a).get_editor_property("aspect_ratio"))
    if "power" in q:
        lights = doc.setdefault("extensions", {}).setdefault(LIGHT, dict(lights=[]))["lights"]
        if LIGHT not in doc.setdefault("extensionsUsed", []): doc["extensionsUsed"].append(LIGHT)
        if light(row) is None:
            row.setdefault("extensions", {})[LIGHT] = dict(light=len(lights))
            lights.append(dict(type="spot" if isinstance(a, ue.SpotLight) else "directional" if isinstance(a, ue.DirectionalLight) else "point"))
        v = lights[light(row)]; v.update(intensity=q["power"][0]*FULL, color=q["hue"])
        if isinstance(a, ue.SpotLight):
            inner, outer = shape(a); v["spot"] = dict(innerConeAngle=math.radians(inner), outerConeAngle=math.radians(outer))


def clear(actors, owned):
    for a in reversed(owned):
        if alive(a): actors.destroy_actor(a)


class World:
    def __init__(self, link, k):
        self.link = link; self.owned = []; self.nodes = {}; self.keys = {}; self.names = {}; self.paints = {}; self.base = {}; self.tracks = []; self.members = {}
        file = link.theirs/f"world-{k}.glb"; self.doc, self.data = read(file)
        self.meshes, self.colors, sky = assets(link.own, file, self.doc, self.data)
        try:
            self.paints = {"materials."+m["name"]: a for m, a in zip(self.doc.get("materials", ()), self.colors)}
            for i in self.doc["scenes"][0]["nodes"]: self.bring(i, None)
            if sky:
                c = self.spawn(ue.SkyLight, "Sky").get_component_by_class(ue.SkyLightComponent)
                c.set_editor_property("source_type", ue.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP); c.set_cubemap(sky)
                c.set_intensity(2**self.doc["scenes"][0].get("extras", {}).get("exposure", 0))
            self.animate(); self.surfaces = {m: surface(m) for m in self.meshes.values()}; self.original = dict(self.surfaces); self.next = 0
            self.members = self.first = self.present(); self.was = self.values(); self.base = dict(self.was); self.parts = self.inner()
        except Exception:
            clear(link.actors, self.owned); raise

    def spawn(self, kind, name):
        a = self.link.actors.spawn_actor_from_class(kind, ue.Vector(), ue.Rotator(), transient=True)
        self.owned.append(a); a.set_folder_path(self.link.outliner); a.set_actor_label(name); a.root_component.set_mobility(ue.ComponentMobility.MOVABLE)
        return a

    def bring(self, i, parent):
        row = self.doc["nodes"][i]; j = light(row); q = {w: row[k] for k, w in TRS.items() if k in row}
        kind = ue.StaticMeshActor
        if j is not None:
            v = self.doc["extensions"][LIGHT]["lights"][j]; kind = {"spot": ue.SpotLight, "point": ue.PointLight, "directional": ue.DirectionalLight}[v["type"]]
            q.update(power=[v.get("intensity", 1)/FULL], hue=v.get("color", [1, 1, 1]))
        if "camera" in row:
            kind = ue.CameraActor; eye = self.doc["cameras"][row["camera"]]["perspective"]; q["fov"] = [eye["yfov"]]
        a = self.spawn(kind, row["name"]); self.nodes[a] = i; key = row.get("extras", {}).get("ashen", "")
        if key and len(key) < 200: self.keys[a] = key
        if parent:
            keep = ue.AttachmentRule.KEEP_RELATIVE; a.attach_to_actor(parent, "None", keep, keep, keep, False)
        if "mesh" in row:
            c = a.get_component_by_class(ue.StaticMeshComponent); c.set_static_mesh(self.meshes[row["mesh"]])
            for slot, p in enumerate(self.doc["meshes"][row["mesh"]]["primitives"]): c.set_material(slot, self.colors[p["material"]])
        if "camera" in row: lens(a).set_aspect_ratio(eye["aspectRatio"])
        if j is not None and kind != ue.DirectionalLight:
            c = lamp(a); c.set_attenuation_radius(100*v.get("range", 60)); c.set_source_radius(100*v.get("extras", {}).get("radius", .05))
            if kind == ue.SpotLight:
                cone = v["spot"]; c.set_outer_cone_angle(math.degrees(cone["outerConeAngle"])); c.set_inner_cone_angle(math.degrees(cone["innerConeAngle"]))
        if aimed(a): q.setdefault("turn", [0, 0, 0, 1])
        place(a, q)
        for child in row.get("children", ()): self.bring(child, a)

    def present(self):
        """What is in our folder of the Outliner or hangs on something of ours. All of it belongs to both programs."""
        here = {a: (a.get_attach_parent_actor(), shape(a)) for a in self.nodes if alive(a)}
        for a in self.link.actors.get_all_level_actors() if self.members else ():
            if a in here or not isinstance(a, KINDS): continue
            up = a
            while up and up not in here: up = up.get_attach_parent_actor()
            if up or str(a.get_folder_path()).split("/")[0] == self.link.outliner: here[a] = a.get_attach_parent_actor(), shape(a)
        return here

    def reshaped(self):
        meshes = list(dict.fromkeys(form[0] for a, (_, form) in self.members.items() if form and isinstance(a, ue.StaticMeshActor)))
        if not meshes: return False
        m = meshes[self.next % len(meshes)]; self.next += 1
        now = surface(m)
        if m in self.surfaces and self.surfaces[m] == now: return False
        self.surfaces[m] = now; return True

    def where(self, a):
        parent = self.members[a][0]
        return where(a, parent and parent not in self.members)

    def inner(self):
        """Moving a piece of a model changes the shape of the model."""
        return {a: self.where(a) for a in self.members if a in self.nodes and a not in self.keys}

    def values(self):
        return {**{k: self.where(a) for a, k in self.keys.items() if a in self.members}, **{k: painted(m) for k, m in self.paints.items()}}

    def change(self, key, obj, q):
        if key in self.paints: paint(obj, q); self.was[key] = painted(obj)
        else: place(obj, q); self.was[key] = self.where(obj)

    def whole(self):
        doc = deepcopy(self.doc); data = bytearray(self.data); nodes = doc["nodes"]; scene = doc["scenes"][0]; scene["nodes"] = []
        taken = {r["name"] for r in nodes} | set(self.names.values()) | set(self.base); index = {}; meshes = {}; colors = {m: i for i, m in enumerate(self.colors)}
        for row in nodes: row.pop("children", None)
        for a in self.members:
            if a in self.nodes: index[a] = self.nodes[a]; continue
            if a not in self.names:
                name = a.get_actor_label(); word = name; i = 1
                while word in taken: i += 1; word = f"{name}_{i}"
                self.names[a] = word; taken.add(word)
            index[a] = len(nodes); nodes.append(dict(name=self.names[a]))
        for i, row in enumerate(nodes):
            if len(row.get("extras", {}).get("ashen", "")) > 200 and i not in index.values(): scene["nodes"].append(i)
        for i, m in enumerate(self.colors):
            p = doc["materials"][i]["pbrMetallicRoughness"]; q = painted(m)
            p.update(baseColorFactor=[*q["color"], p["baseColorFactor"][3]], roughnessFactor=q["rough"][0], metallicFactor=q["metal"][0])
        with TemporaryDirectory(dir=self.link.own) as tmp:
            file = Path(tmp)/"asset.glb"
            for a, (parent, form) in self.members.items():
                i = index[a]; row = nodes[i]
                if parent in index: nodes[index[parent]].setdefault("children", []).append(i)
                else: scene["nodes"].append(i)
                record(doc, row, a, self.where(a))
                if not isinstance(a, ue.StaticMeshActor): continue
                if a in self.first and form == self.first[a][1] and (not form or self.original[form[0]] == self.surfaces[form[0]]): continue
                for k in ("mesh", "skin", "weights"): row.pop(k, None)
                if not form: continue
                mesh, slots = form[:2]
                if mesh not in meshes: meshes[mesh] = append(doc, data, file, mesh)["meshes"][0]
                new = deepcopy(meshes[mesh])
                for p, m in zip(new["primitives"], slots):
                    if m and m not in colors:
                        colors[m] = len(doc["materials"]); append(doc, data, file, m)
                    if m: p["material"] = colors[m]
                row["mesh"] = len(doc["meshes"]); doc["meshes"].append(new)
        new = self.link.own/"world.new"; write(new, doc, data); new.replace(self.link.own/f"world-{self.link.last+1}.glb"); self.link.last += 1
        for a, name in self.names.items():
            if a in index and a not in self.keys: self.keys[a] = name; self.was[name] = self.where(a)

    def animate(self):
        """Ashen writes tightly packed floats and linear keys, including KHR_animation_pointer."""
        def rows(i):
            r = self.doc["accessors"][i]; b = self.doc["bufferViews"][r["bufferView"]]; start = b.get("byteOffset", 0)+r.get("byteOffset", 0)
            return memoryview(self.data)[start:start+b["byteLength"]].cast("f")
        actors = {i: a for a, i in self.nodes.items()}; eyes = {}; lights = {}
        for i, r in enumerate(self.doc["nodes"]):
            if "camera" in r: eyes[r["camera"]] = actors[i]
            if light(r) is not None: lights[light(r)] = actors[i]
        for clip in self.doc.get("animations", ()):
            for ch in clip["channels"]:
                t = ch["target"]; s = clip["samplers"][ch["sampler"]]; path = t["path"]
                if path in TRS: a, w = actors[t["node"]], TRS[path]
                elif path == "pointer":
                    p = t["extensions"]["KHR_animation_pointer"]["pointer"].split("/")
                    if p[1] == "materials" and p[-1] in PBR: a, w = self.colors[int(p[2])], PBR[p[-1]]
                    elif p[1] == "cameras": a, w = eyes[int(p[2])], "fov"
                    elif p[2] == LIGHT: a, w = lights[int(p[4])], "power" if p[-1] == "intensity" else "hue"
                    else: continue
                else: continue
                self.tracks.append((a, w, rows(s["input"]), rows(s["output"])))
        self.at = 0.; self.animated = {}

    def seek(self, at):
        if at == self.at: return
        self.at = at; keys = {**self.keys, **{m: k for k, m in self.paints.items()}}
        for a, w, times, values in self.tracks:
            key = keys.get(a)
            if not alive(a) or w in self.link.edits.get(key, {}): continue
            j = min(bisect_right(times, at), len(times)-1); i = max(0, j-1); n = len(values)//len(times)
            u = min(1., (at-times[i])/(times[j]-times[i])) if j > i else 0.
            left, right = values[i*n:i*n+n], values[j*n:j*n+n]
            sign = -1 if w == "turn" and sum(x*y for x, y in zip(left, right)) < 0 else 1
            v = [(1-u)*x+u*sign*y for x, y in zip(left, right)]
            if w == "turn": v = [x/math.hypot(*v) for x in v]
            if w == "power": v[0] /= FULL
            if key: self.animated.setdefault(key, {})[w] = v[:3] if w == "color" else v
            if isinstance(a, ue.Actor): place(a, {w: v})
            else: paint(a, {w: v})
        self.was = self.values(); self.parts = self.inner()


class Link:
    def __init__(self, folder):
        self.theirs, self.own = (Path(folder).expanduser().resolve()/k for k in ("ashen", SIDE)); self.own.mkdir(exist_ok=True)
        self.actors = ue.get_editor_subsystem(ue.EditorActorSubsystem); self.editor = ue.get_editor_subsystem(ue.UnrealEditorSubsystem); self.level = self.editor.get_editor_world()
        self.outliner = "Ashen_"+uuid4().hex[:8]
        self.start = self.last = max((int(m[1]) for p in self.own.iterdir() if (m := re.fullmatch(r"world-(\d+)\.glb", p.name))), default=0)
        file = self.own/"now.json"; self.n = json.loads(file.read_bytes())["n"] if file.exists() else 0
        self.on = self.world = self.made = 0; self.here = self.mark = self.asked = self.wrong = None; self.dirty = 0.; self.edits = {}; self.due = self.busy = False
        self.through = self.shown = self.look = self.drawn = self.handle = None; self.at = self.next = 0.

    def gather(self):
        h = self.here; now = time.monotonic(); members = h.present()
        if members != h.members: h.members = members; self.dirty = now
        inner = h.inner()
        if inner != h.parts: h.parts = inner; self.dirty = now
        if h.reshaped(): self.dirty = now
        for key, q in h.values().items():
            new = {w: [self.n+1, v] for w, v in q.items() if apart(v, h.was[key][w])}
            if new: h.was[key] = q; self.edits.setdefault(key, {}).update(new); self.due = True
        if self.dirty and now-self.dirty > .8:
            self.dirty = now+5; h.whole(); self.world, self.made = self.last, self.n+1; self.dirty = 0.; self.due = True

    def load(self, k, called):
        old = self.here; h = World(self, k)
        try:
            if old: clear(self.actors, [*old.owned, *(a for a in old.members if a not in old.nodes)])
        except Exception:
            clear(self.actors, h.owned); raise
        self.here, self.on = h, k; self.world = self.made = 0; self.wrong = self.asked = None; self.due = True
        self.edits = {key: q for name, q in self.edits.items() if (key := name if name in h.base else called.get(name)) in h.base}
        ue.log(f"Ashen world {k} in {self.outliner}")

    def hear(self):
        file = self.theirs/"now.json"; mark = file.stat().st_mtime_ns
        if mark == self.mark: return
        q = json.loads(file.read_bytes()); seen = q.get("seen", {}).get(SIDE, 0); wrong = q.get("wrong", {}).get(SIDE, {})
        self.n = max(self.n, seen)
        self.edits = {key: new for key, fields in self.edits.items() if (new := {w: e for w, e in fields.items() if e[0] > seen})}
        reason = wrong.get("why") if self.world and wrong.get("world") == self.world else None
        if reason and reason != self.wrong: ue.log_warning("Ashen: "+reason)
        self.wrong = reason
        if q["world"] != self.on:
            if not self.asked or self.asked[0] != q["world"]: self.asked = q["world"], self.n+self.due
            if self.on and (self.asked[1] > seen or self.dirty or self.wrong or self.made > seen): return
            self.load(q["world"], q.get("names", {}).get(SIDE, {}))
        h = self.here
        for key, a in {**{k: a for a, k in h.keys.items() if a in h.members and a in h.nodes}, **h.paints}.items():
            if key not in h.base: continue
            told = {**h.base[key], **h.animated.get(key, {}), **q.get("things", {}).get(key, {}), **{w: v for w, (_, v) in self.edits.get(key, {}).items()}}
            new = {w: v for w, v in told.items() if w in h.was[key] and apart(v, h.was[key][w], 6e-3 if w in ("hue", "color") else 1e-5)}
            if new: h.change(key, a, new)
        if "look" in q and q["look"] != self.drawn:
            self.look = ue.RenderingLibrary.import_file_as_texture2d(self.level, str(self.theirs/"look.png")); self.drawn = q["look"]
        self.mark = mark

    def speak(self, off=False):
        eye = where(self.through, True) if self.through and alive(self.through) else None
        shown = dict(at=round(self.at, 3), eye=eye)
        if not self.due and shown == self.shown and not off: return
        new = self.own/"now.json.new"; new.write_text(json.dumps(dict(n=self.n+1, edits=self.edits, world=self.world, off=off, **shown)), encoding="utf8"); new.replace(self.own/"now.json")
        self.n += 1; self.due = False; self.shown = shown
        if self.world and self.made == self.n and self.last > self.start+1: (self.own/f"world-{self.last-1}.glb").unlink(missing_ok=True)

    def tick(self):
        if self.busy: return
        if self.editor.get_editor_world() != self.level: self.leave(); return
        self.busy = True
        try:
            if self.here: self.gather()
            self.hear(); self.here.seek(self.at); self.speak()
        finally: self.busy = False

    def beat(self, delta):
        if time.monotonic() < self.next: return
        self.next = time.monotonic()+.15
        try: self.tick()
        except Exception as exc: self.next += 5; ue.log_warning(f"Ashen: {exc}")

    def leave(self):
        if self.handle is not None: ue.unregister_slate_post_tick_callback(self.handle); self.handle = None
        if self.on: self.speak(True); self.on = 0


_active = None


def link(folder):
    global _active
    if _active: _active.leave()
    _active = Link(folder); _active.tick(); _active.handle = ue.register_slate_post_tick_callback(_active.beat)
    return _active


def goodbye():
    if _active: _active.leave()


ue.register_python_shutdown_callback(goodbye)
