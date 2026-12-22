# motion.elf with its real weights on this machine's GPU: prompts in, embeddings and clips out.
#   godot --path tests/bintr --rendering-driver vulkan --script run_clip.gd -- --elf=E --models=M --out=DIR
#         --prompts=FILE (key=prompt lines) [--seconds=S --seed=N --env="KIMODO_STEPS=50 ..."] [--embeddings=DIR]
# M holds Kimodo-SOMA-RP-v1.1-gguf/ and Kimodo-Qwen3-0.6B-gguf/. DIR gets <key>.emb.f32, <key>.raw.f32 (the sampler's
# output) and <key>.transforms.f32, which tools/motion_native compares. --embeddings passes DIR/<key>.f32 in from the
# host instead of encoding. It needs a window: headless Godot has no RenderingDevice.
extends SceneTree

const WAIT_GPU := 1
const READ := 2
const UPLOAD := 3
const COOP := 4
const DONE := 5
const ERROR := 6

var a := { seconds = "2", seed = "7", env = "KIMODO_STEPS=50" }
var sb: Object
var rd: RenderingDevice
var files := {}
var clips := {}
var data := PackedByteArray()
var uploaded := 0
var started := 0


func _initialize() -> void:
	for arg in OS.get_cmdline_user_args():
		var kv := arg.trim_prefix("--").split("=", true, 1)
		a[kv[0]] = kv[1] if kv.size() > 1 else ""
	if not ClassDB.class_exists("Sandbox"):
		return _fail("the Sandbox class is not registered")
	rd = RenderingServer.create_local_rendering_device()
	if rd == null:
		return _fail("no RenderingDevice")
	sb = ClassDB.instantiate("Sandbox")
	sb.memory_max = 1024
	sb.references_max = 65536
	sb.allocations_max = 1000000
	sb.execution_timeout = 1000000
	sb.load_buffer(FileAccess.get_file_as_bytes(a.elf))
	if not sb.has_function("motion_embedding"):
		return _fail("%s did not load" % a.elf)
	DirAccess.make_dir_recursive_absolute(a.out)
	print(sb.vmcall("motion_open", rd, 16384, a.models))
	print(sb.vmcall("motion_env", a.env))
	started = Time.get_ticks_msec()
	for line in FileAccess.get_file_as_string(a.prompts).split("\n", false):
		var kv := line.split("=", true, 1)
		if a.has("embeddings"):
			var e := FileAccess.get_file_as_bytes("%s/%s.f32" % [a.embeddings, kv[0]]).to_float32_array()
			print(sb.vmcall("motion_prompt_embedding", kv[1], e))
		var queued := str(sb.vmcall("motion_generate", "kimodo_soma", kv[1], float(a.seconds), int(a.seed)))
		if not queued.begins_with("QUEUED "):
			return _fail(queued)
		clips[int(queued.trim_prefix("QUEUED "))] = kv


# One frame: serve the job's file requests, stop where it waits.
func _process(_delta: float) -> bool:
	if clips.is_empty():
		return true
	while true:
		var r = sb.vmcall("motion_pump", data)
		data = PackedByteArray()
		if typeof(r) != TYPE_ARRAY or r.size() < 3:
			_fail("motion_pump returned %s" % str(r))
			return true
		var h: PackedInt64Array = r[0]
		match h[0]:
			READ:
				data = _bytes(r[1], h[1], h[2])
			UPLOAD:
				var bytes := _bytes(r[1], h[1], h[2])
				uploaded += bytes.size()
				rd.buffer_update(r[2], h[3], bytes.size(), bytes)
			WAIT_GPU, COOP:
				return false
			DONE:
				_finish()
				return true
			_:
				_fail(str(r[1]))
				return true
	return false


func _bytes(path: String, offset: int, count: int) -> PackedByteArray:
	if not files.has(path):
		files[path] = FileAccess.open(path, FileAccess.READ)
	var f: FileAccess = files[path]
	if f == null:
		return PackedByteArray()
	f.seek(offset)
	return f.get_buffer(count)


func _finish() -> void:
	var failed := 0
	for id in clips:
		var c: Dictionary = sb.vmcall("motion_result", id)
		print("%s %s" % [clips[id][0], sb.vmcall("motion_status", id)])
		_store(clips[id][0] + ".emb.f32", sb.vmcall("motion_embedding", clips[id][1]))
		if c.state != "DONE":
			failed += 1
			continue
		_store(clips[id][0] + ".raw.f32", sb.vmcall("motion_raw", id))
		_store(clips[id][0] + ".transforms.f32", c.transforms)
	print(sb.vmcall("motion_output"))
	print("uploaded %d B, %d ms, %s" % [uploaded, Time.get_ticks_msec() - started, sb.vmcall("motion_stats")])
	print("%d of %d clips done" % [clips.size() - failed, clips.size()])
	sb.free()
	rd.free()
	quit(1 if failed > 0 else 0)


func _store(file: String, floats: PackedFloat32Array) -> void:
	FileAccess.open(a.out.path_join(file), FileAccess.WRITE).store_buffer(floats.to_byte_array())


func _fail(why: String) -> void:
	print("FAIL %s" % why)
	clips.clear()
	quit(1)
