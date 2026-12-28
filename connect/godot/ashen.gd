@tool
## Ashen Engine in Godot 4. Put this on an empty Node3D and set Folder to the folder that `./run.sh agent link SCENE` answers with.
## Both programs then stay in the same world, in the editor and in a running game: what moves here moves there and the other way round.
## Copyright 2026 the makers of Ashen Engine. Apache License 2.0.
extends Node3D

const WORD := "ashen"
const FULL := 683.0
## The folder of the link.
@export_global_dir var folder := "":
	set(value): folder = value; forget()
## Let Ashen draw what this camera sees. Without one it draws what its own camera sees.
@export var through: Camera3D
## Tell Ashen of things that were added or taken away too. Then the whole world goes over once nothing was added for a moment.
@export var things := true
## Ashen's newest picture of the world, for a TextureRect or anything else.
@export var look: Texture2D

var world: Node3D
var player: AnimationPlayer
var known := {}
var sent := {}
var heard := {}
var base := {}
var pending := {}
var members := {}
var own := 0
var last := 0
var dirty := 0.0
var told := 0
var paints := {}
var on := 0
var count := int(Time.get_unix_time_from_system() * 10) % 1000000000
var mark := ""
var drawn := 0.0
var seen := ""
var wait := 0.0
var strength := 1.0


func forget() -> void:
	mark = ""; on = 0; known = {}; sent = {}; paints = {}; heard = {}; base = {}; pending = {}; members = {}; own = 0; dirty = 0.0


func _process(delta: float) -> void:
	wait += delta
	if folder == "" or wait < 0.1: return
	wait = 0.0
	var was := on; var tell := gather()
	if tell: told = count + 1
	hear()
	speak(tell or on != was)


## While the scene is saved in the editor, what came from Ashen stays out of it.
func _notification(what: int) -> void:
	if world and what == NOTIFICATION_EDITOR_PRE_SAVE: owned(null)
	if world and what == NOTIFICATION_EDITOR_POST_SAVE: owned(get_tree().edited_scene_root)


func owned(who: Node) -> void:
	if not Engine.is_editor_hint(): return
	world.owner = who
	for n: Node in world.find_children("*", "", true, false): n.owner = who


## Everything Ashen says: a new world, or things that are somewhere else now.
func hear() -> void:
	var text := FileAccess.get_file_as_string(folder.path_join(WORD).path_join("now.json"))
	if text == "" or text == mark: return
	var now: Variant = JSON.parse_string(text)
	if not now is Dictionary: return
	var seen_: int = int(now.get("seen", {}).get("godot", 0))
	if int(now.world) != on:
		if on > 0 and (dirty > 0.0 or told > seen_): return      # first Ashen takes in what is new here
		load_world(int(now.world))
	mark = text
	if int(now.world) != on: return
	var old := heard; heard = now.get("things", {})
	for key: String in old.merged(heard):           # what is not listed any more is again as it was, and what changed here since is newer
		var a: Dictionary = old.get(key, {}); var b: Dictionary = heard.get(key, {}); var new := {}
		for field: String in a.merged(b):
			var value: Variant = b.get(field, base.get(key, {}).get(field))
			if a.get(field) != b.get(field) and pending.get(key + ":" + field, 0) <= seen_ and value != null: new[field] = value
		if new.is_empty(): continue
		if key.begins_with("materials."):
			var m: BaseMaterial3D = paints.get(key.substr(10), {}).get("is")
			if m: paint(m, new); paints[key.substr(10)].was = painted(m)
		elif known.has(key) and is_instance_valid(known[key].is):
			place(known[key].is, new); known[key].was = where(known[key].is)
	if float(now.get("look", 0)) != drawn:
		drawn = float(now.get("look", 0))
		var im := Image.load_from_file(folder.path_join(WORD).path_join("look.png"))
		if im: look = ImageTexture.create_from_image(im)


func load_world(k: int) -> void:
	var file := folder.path_join(WORD).path_join("world-%d.glb" % k)
	var from := GLTFDocument.new(); var state := GLTFState.new(); state.set_handle_binary_image(GLTFState.HANDLE_BINARY_EMBED_AS_UNCOMPRESSED)
	if from.append_from_file(file, state) != OK: push_warning("Ashen: %s does not open" % file); return
	var new := from.generate_scene(state, 60.0)
	if world: remove_child(world); world.queue_free()
	forget(); world = new; world.name = "Ashen"; add_child(world); on = k
	var told: Variant = state.json.get("scenes", [{}])[0].get("extras", {}); strength = pow(2.0, float(told.get("exposure", 0.0)))
	for i: int in state.json.get("nodes", []).size():
		var row: Dictionary = state.json.nodes[i]; var said: Variant = row.get("extras", {}).get(WORD, ""); var node: Node = world.find_child(state.nodes[i].resource_name, true, false)
		if node == null: node = world.find_child(String(row.get("name", "")).validate_node_name(), true, false)
		if node is Light3D: lamp(node, row, state.json)
		if node is Node3D and said is String and said != "" and said.length() < 200 and not known.has(said): known[said] = {"is": node}
		if node is Camera3D and said == "camera": node.current = true
	for m: Material in state.materials:
		if m is BaseMaterial3D and m.resource_name != "": paints[m.resource_name] = {"is": m, "was": painted(m)}
	heaven(file.get_basename() + ".hdr")
	player = world.find_children("*", "AnimationPlayer", true, false).front() if world.find_children("*", "AnimationPlayer", true, false) else null
	var moved := {}
	if player:
		for word in player.get_animation_list():
			var a := player.get_animation(word); a.loop_mode = Animation.LOOP_LINEAR
			for t in a.get_track_count():
				if String(a.track_get_path(t)).ends_with(":light_energy"):
					for key in a.track_get_key_count(t): a.track_set_key_value(t, key, float(a.track_get_key_value(t, key)) / FULL / PI)
				if not ":" in String(a.track_get_path(t)) or a.track_get_type(t) != Animation.TYPE_VALUE or String(a.track_get_path(t)).get_slice(":", 1) in ["light_energy", "light_color", "fov"]: moved[player.get_node(player.root_node).get_node_or_null(NodePath(a.track_get_path(t).get_concatenated_names()))] = true
		if not Engine.is_editor_hint(): player.play(player.get_animation_list()[0])
	for key: String in known: known[key].was = where(known[key].is); known[key].moves = moved.has(known[key].is); base[key] = known[key].was
	for word: String in paints: base["materials." + word] = paints[word].was
	members = present(); owned(get_tree().edited_scene_root if Engine.is_editor_hint() else null)


## All there is in the world, apart from what Godot needs to show it.
func present() -> Dictionary:
	var out := {}
	for n: Node in world.find_children("*", "Node3D", true, false): out[n.get_instance_id()] = true
	return out


## The whole world as a file, with light counted as files do.
func give() -> void:
	var sky := world.get_node_or_null("Sky"); var lamps := world.find_children("*", "Light3D", true, false)
	var at := player.current_animation_position if player and player.is_playing() else -1.0
	if at >= 0.0: player.seek(0.0, true)
	if sky: world.remove_child(sky)
	shine(lamps, FULL * PI)
	var to := GLTFDocument.new(); var state := GLTFState.new(); var place := folder.path_join("godot"); DirAccess.make_dir_recursive_absolute(place)
	for f in DirAccess.get_files_at(place): last = maxi(last, int(f.trim_prefix("world-").get_basename()) if f.begins_with("world-") else 0)
	var fine := to.append_from_scene(world, state) == OK and to.write_to_filesystem(state, place.path_join("new.glb")) == OK
	shine(lamps, 1.0 / FULL / PI)
	if sky: world.add_child(sky)
	if at >= 0.0: player.seek(at, true)
	if not fine: push_warning("Ashen: the world could not be written"); return
	last += 1; own = last; DirAccess.rename_absolute(place.path_join("new.glb"), place.path_join("world-%d.glb" % own)); sent = {}; pending = {}
	if FileAccess.file_exists(place.path_join("world-%d.glb" % (own - 1))): DirAccess.remove_absolute(place.path_join("world-%d.glb" % (own - 1)))


func shine(lamps: Array, much: float) -> void:
	for l: Light3D in lamps: l.light_energy *= much
	for word in (player.get_animation_list() if player else []):
		var a := player.get_animation(word)
		for t in a.get_track_count():
			if String(a.track_get_path(t)).ends_with(":light_energy"):
				for key in a.track_get_key_count(t): a.track_set_key_value(t, key, float(a.track_get_key_value(t, key)) * much)


## Files count light in candela and lux. Godot counts what a white wall sends back.
func lamp(node: Light3D, row: Dictionary, root: Dictionary) -> void:
	var q: Dictionary = root.extensions.KHR_lights_punctual.lights[int(row.extensions.KHR_lights_punctual.light)]
	node.light_energy = float(q.get("intensity", 1.0)) / FULL / PI; node.shadow_enabled = true
	if node is OmniLight3D: node.omni_range = 60.0; node.omni_attenuation = 2.0
	if node is SpotLight3D: node.spot_range = 60.0; node.spot_attenuation = 2.0


func heaven(file: String) -> void:
	var im := Image.load_from_file(file) if FileAccess.file_exists(file) else null
	if im == null: return
	var sky := Sky.new(); var over := PanoramaSkyMaterial.new(); over.panorama = ImageTexture.create_from_image(im); sky.sky_material = over
	var air := Environment.new(); air.background_mode = Environment.BG_SKY; air.sky = sky; air.ambient_light_source = Environment.AMBIENT_SOURCE_SKY; air.tonemap_mode = Environment.TONE_MAPPER_FILMIC; air.tonemap_exposure = strength; air.tonemap_white = 4.0
	var one := WorldEnvironment.new(); one.environment = air; one.name = "Sky"; world.add_child(one)


func painted(m: BaseMaterial3D) -> Dictionary:
	var c := m.albedo_color.srgb_to_linear(); return {"color": [c.r, c.g, c.b], "rough": [m.roughness], "metal": [m.metallic]}


func paint(m: BaseMaterial3D, q: Dictionary) -> void:
	if q.has("color"): m.albedo_color = Color(q.color[0], q.color[1], q.color[2], m.albedo_color.srgb_to_linear().a).linear_to_srgb()
	if q.has("rough"): m.roughness = q.rough[0]
	if q.has("metal"): m.metallic = q.metal[0]


## Where a thing is, the way files say it.
func where(node: Node3D) -> Dictionary:
	var at := node.position; var turn := node.quaternion; var size := node.scale; var out := {"move": [at.x, at.y, at.z], "turn": [turn.x, turn.y, turn.z, turn.w]}
	if node is Camera3D: out["fov"] = [deg_to_rad(node.fov)]
	elif node is Light3D: var c: Color = node.light_color.srgb_to_linear(); out["power"] = [node.light_energy * PI]; out["hue"] = [c.r, c.g, c.b]
	else: out["size"] = [size.x, size.y, size.z]
	return out


func place(node: Node3D, q: Dictionary) -> void:
	if q.has("move"): node.position = Vector3(q.move[0], q.move[1], q.move[2])
	if q.has("turn"): var size := node.scale; node.quaternion = Quaternion(q.turn[0], q.turn[1], q.turn[2], q.turn[3]).normalized(); node.scale = size
	if q.has("size") and not node is Light3D and not node is Camera3D: node.scale = Vector3(q.size[0], q.size[1], q.size[2])
	if node is Camera3D and q.has("fov"): node.fov = rad_to_deg(q.fov[0])
	if node is Light3D and q.has("power"): node.light_energy = q.power[0] / PI
	if node is Light3D and q.has("hue"): node.light_color = Color(q.hue[0], q.hue[1], q.hue[2]).linear_to_srgb()


func apart(a: Array, b: Array) -> bool:
	for i in a.size():
		if absf(a[i] - b[i]) > 1e-4: return true
	return false


## Everything that is not as it was when it came or was last told.
func gather() -> bool:
	if world == null: return false
	var tell := false; var rows := {}
	for key: String in known:
		if is_instance_valid(known[key].is) and known[key].is.is_inside_tree() and not known[key].get("moves", false): rows[key] = [known[key], where(known[key].is)]
	for word: String in paints: rows["materials." + word] = [paints[word], painted(paints[word].is)]
	for key: String in rows:
		var was: Dictionary = rows[key][0].was; var now: Dictionary = rows[key][1]
		for field: String in now:
			if apart(now[field], was[field]):
				if not sent.has(key): sent[key] = {}
				sent[key][field] = now[field]; pending[key + ":" + field] = count + 1; tell = true
		rows[key][0].was = now
	if things:
		var there := present()
		if there != members: members = there; dirty = Time.get_unix_time_from_system()
		elif dirty > 0.0 and Time.get_unix_time_from_system() - dirty > 0.8: dirty = 0.0; give(); tell = true
	return tell


func speak(tell: bool) -> void:
	if world == null: return
	var eye: Variant = null
	if through: var t := through.global_transform; var r := t.basis.get_rotation_quaternion(); eye = {"move": [t.origin.x, t.origin.y, t.origin.z], "turn": [r.x, r.y, r.z, r.w], "fov": [deg_to_rad(through.fov)]}
	var shown := {"eye": eye, "at": snappedf(player.current_animation_position, 0.001) if player and player.is_playing() and Engine.is_editor_hint() else 0.0}
	if JSON.stringify(shown) != seen: seen = JSON.stringify(shown); tell = true
	if not tell: return
	count += 1; var place_ := folder.path_join("godot"); DirAccess.make_dir_recursive_absolute(place_); var file := place_.path_join("now.json")
	var out := FileAccess.open(file + ".new", FileAccess.WRITE); out.store_string(JSON.stringify({"n": count, "on": on, "world": own, "things": sent, "heard": heard}.merged(shown))); out.close(); DirAccess.rename_absolute(file + ".new", file)
