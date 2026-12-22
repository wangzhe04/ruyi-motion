"""Upgrade the Motion bridge in a release archive or in the host builder's private stage.

Workbench 3.1.0-rc.13 and later know the asset tools themselves and stay as they are. Since HyperLink modules exist there,
the engine's tool list says how each tool is used, and the source says which version of that contract it reads.

Only patch known, single-line Workbench 2.0 anchors. Preserve every source line range,
reconstruct the server in manifest order and refuse stale, mixed or unknown layouts.
"""
import hashlib
import json
import posixpath
import re
import subprocess

BRIDGE = "motion-assets-v2"
BUILD = "HyperLink-build.json"
SERVER = "app/server.js"
CONTRACT = "const RUYI_HYPERLINK_CONTRACT = 1;"
MODULES = "app/src/manifest.json"
MASTERS = ("motion_asset_import", "motion_keyframe", "motion_follow")
JOBS = MASTERS + ("motion_asset_inspect", "motion_asset_ue")
_BASE = ("kimodo_generate", "kimodo_convert", "kimodo_review", "kimodo_score", "motion_compose",
         "motion_editor_import", "motion_editor_playback", "motion_analyze", "motion_audition", "motion_loop")
_CLIPS = ("kimodo_generate", "kimodo_convert", "motion_compose", "motion_loop")


def _array(items, separator=","):
    return "[" + separator.join(repr(x) for x in items) + "]"


def _rules(planning=False, *, legacy=False):
    original = _BASE + (("motion_keyframe",) if planning else ())
    masters = "['kimodo_generate','kimodo_convert',...editing]" if planning else _array(_CLIPS)
    more = "['kimodo_generate','kimodo_convert',...editing,'motion_follow','motion_asset_import']" if planning else _array(_CLIPS + MASTERS)
    brief = "brief:{...RuyiMotionBrief.capabilities,...planning()},measurements:" if planning else "brief:RuyiMotionBrief.capabilities,measurements:"
    startup = "^toolbox_kimodo__(kimodo_info|motion_(?:compose|plan|guide))$" if planning else "^toolbox_kimodo__(kimodo_info|motion_compose)$"
    # Keep guided submissions under the host's existing rlinkBrief policy. Only the
    # queue/wait list grows. Inspection and UE source samples are never masters.
    hint = ("Check kimodo_info and its rlink.capabilities, then motion_guide topics=[\"engine\"]. "
            "For existing clips use topics=[\"assets\"]. Read a granted UE sequence with motion_asset_ue. "
            "Use motion_asset_inspect then motion_asset_import. Review motion.npz and use "
            "topics=[\"delivery\"] before separately authorized editor writes.")
    guide = "motionGuide:identities.get('motion')?" + json.dumps(hint) + ":undefined,"
    # Asset-only questions do not need the large generation brief or pose schemas up front.
    query = "if (!select && args.action==='capabilities' && args.query==='motion')"
    asset_hint = ("Check kimodo_info for inbox, paths and actual tools. Read motion_guide topics=['assets'] as needed. "
                  "For a granted UE sequence use motion_asset_ue. Otherwise motion_asset_inspect, then motion_asset_import. "
                  "Reuse next.common / next.arguments, including expectedSources. Use the returned master motion.npz. "
                  "Load missing tools by name with tool_load. For edits and export use motion_compose. "
                  "Use motion_analyze and kimodo_review on the edited master. Check exportReadback and delivery. "
                  "Only write projects with permission.")
    assets = ("if (!select && args.action==='capabilities' && args.query==='assets') "
              "return {ok:true,schema,version:'2.0.0',available:!!identities.get('motion'),"
              "motionGuide:identities.get('motion')?" + json.dumps(asset_hint) + ":undefined}; ")
    yield "04k-hyperlink.js", (
        *(() if legacy else ((query, assets + query),)),
        ("const jobs = new Set(" + _array(original, ", ") + ");",
         "const jobs = new Set(" + _array(_BASE + JOBS, ", ") + ");"),
        (masters + ".includes(row.operation)", more + ".includes(row.operation)"),
        (brief, guide + brief),
        ("motion: { waitSeconds: [0,300]", guide + "motion: { waitSeconds: [0,300]"),
    )
    yield "04-permission-runtime.js", (
        (_array(original + ("kimodo_status",)) + ".includes(t.name)",
         _array(_BASE + JOBS + ("kimodo_status",)) + ".includes(t.name)"),
    )
    # This filters the already policy-checked live tool catalog. Do not change
    # access tiers, auto-discovery, quotas or privacy mode.
    starter = "^toolbox_kimodo__(kimodo_info|motion_guide|motion_compose|motion_plan|motion_asset_inspect)$"
    source = r"/\b(?:fbx|glb|gltf|bvh|mixamo|mocap|blend)\b|动捕|animation[ _-]?sequence|blender action/i"
    small = "/^toolbox_kimodo__(kimodo_info|motion_guide|motion_asset_inspect|kimodo_status)$/"
    yield "07-autonomy.js", (
        ("motion capture|animate/i.test(String(message || ''))",
         r"motion capture|animate|\b(?:fbx|glb|gltf|bvh|mixamo|mocap)\b|动捕|animation[ _-]?sequence|hyperlink.{0,16}motion/i.test(String(message || ''))"),
        (startup, starter) if legacy else ("/" + startup + "/", f"({source}.test(String(message || ''))?{small}:/{starter}/)"),
        ("'Kimodo', 'motion audition', '动作预算']",
         "'Kimodo', 'motion audition', '动作预算', 'motion_guide', 'FBX', 'Blender Action', 'UE Animation Sequence', '动捕']"),
    )
    zh = ('先读 action=capabilities。用 kimodo_info 确认能力和路径。用 motion_guide topics=["engine"] 选工作流。'
          '已有动作先读 assets，已授权的 UE 序列用 motion_asset_ue 采样，再用 motion_asset_inspect 检查、'
          'motion_asset_import 导入。主动作是 motion.npz，交付前读 delivery。') if legacy else (
          '先读 action=capabilities。现成动画文件或 UE 序列加 query=assets，按需只读相关 motion_guide 主题。'
          '缺工具时用 tool_load 按名加载。其他动作先用 kimodo_info 确认能力，读 engine 选工作流。')
    en = hint if legacy else ("For existing animation files or UE sequences add query=assets. "
                              "Use tool_load for missing tools. Otherwise " + hint)
    yield "06b-prompt-registry.js", (
        ("先读 action=capabilities。", zh),
        ("单动作使用 action=brief", "需要生成或复评单动作时使用 action=brief"),
        ("use hyperlink action=capabilities. Add query=actions", 'use hyperlink action=capabilities. ' + en +
         " Add query=actions"),
        ("Single clips use action=brief", "For single clip generation or audition use action=brief"),
    )


def native(modules):
    """True when the Workbench source itself tracks, waits for and guides every asset tool."""
    if CONTRACT.encode() in modules.get("app/src/04ja-hyperlink-modules.js", b""):
        return True
    bridge = modules.get("app/src/04k-hyperlink.js", b"").decode("utf8")
    tools = modules.get("app/src/04-permission-runtime.js", b"").decode("utf8")
    # The patched bridge below names the tools too. Only the native one has its own guide constant.
    return ("const assetGuide =" in bridge and "args.query==='assets'" in bridge
            and all(f"'{name}'" in body for name in JOBS for body in (bridge, tools)))


def _replace(modules):
    if native(modules):
        return {}
    changed = {}
    states = set()
    planning = b"const editing = new Set(" in modules.get("app/src/04k-hyperlink.js", b"")
    # Accept an intact v1 overlay as input. Partially upgraded inputs still fail closed.
    old = dict(_rules(planning, legacy=True))
    legacy = all(modules.get("app/src/" + file, b"").count(after.encode()) == 1
                 for file, pairs in old.items() for _, after in pairs)
    for file, replacements in _rules(planning):
        name = "app/src/" + file
        if name not in modules:
            raise ValueError("Incompatible Workbench, missing " + name)
        body = modules[name].decode("utf8")
        if legacy:
            for before, after in old[file]:
                body = body.replace(after, before)
        for before, after in replacements:
            if body.count(after) == 1 and before not in body.replace(after, ""):
                states.add("current")
            elif body.count(before) == 1 and after not in body:
                states.add("upgrade")
                body = body.replace(before, after)
            else:
                raise ValueError(f"Incompatible Workbench anchor in {name}: {before[:80]}")
        updated = body.encode("utf8")
        if updated.count(b"\n") != modules[name].count(b"\n"):
            raise ValueError("Unexpected line change in " + name)
        if updated != modules[name]:
            changed[name] = updated
    if len(states) != 1:
        raise ValueError("Mixed versions of the Workbench Motion bridge")
    return changed


def adapt(read):
    """Read only names declared in the build manifest. No embedded JS is executed."""
    manifest = json.loads(read(MODULES))
    line, parts = 1, {}
    for module in manifest.get("modules", []):
        if not isinstance(module, dict) or not re.fullmatch(r"[A-Za-z0-9._-]+\.js", module.get("file", "")):
            raise ValueError("Invalid Workbench source manifest")
        name = "app/src/" + module["file"]
        body = read(name)
        end = line + body.count(b"\n")
        if (name in parts or not body or b"\r" in body or module.get("startLine") != line
                or module.get("endLine") != end):
            raise ValueError("Stale Workbench source manifest at " + name)
        line = end + 1
        parts[name] = body
    previous = read(SERVER)
    if previous != b"\n".join(parts.values()):
        raise ValueError("Workbench app/server.js differs from its source modules")
    changed = _replace(parts)
    parts.update(changed)
    server = b"\n".join(parts.values())
    subprocess.run(["node", "--check", "-"], input=server, check=True)
    if previous != server:
        changed[SERVER] = server
    return changed


def stage_host(stage):
    """Only used before pkg compiles the standalone exe from a temporary git archive."""
    for name, body in adapt(lambda key: (stage / key).read_bytes()).items():
        (stage / name).write_bytes(body)


def absent(archive):
    """Scripts of the page that another one loads and the archive does not have."""
    names, gone = set(archive.namelist()), set()
    for name in names:
        if name.startswith("app/public/") and name.endswith(".js"):
            text = re.sub(r"(?m)^\s*(?://|/?\*).*$", "", archive.read(name).decode("utf8"))      # Comments quote imports too.
            for path in re.findall(r"""(?:\bfrom|\bimport)\s*\(?\s*['"](\.{1,2}/[^'"?#]+\.js)['"]""", text):
                target = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
                if target not in names:
                    gone.add(target)
    return sorted(gone)


def archive_changes(archive):
    """Return replacements for the outgoing archive only. Never modify the supplied zip."""
    names = set(archive.namelist())

    def read(name):
        if name not in names or archive.getinfo(name).file_size > 64 * 1024**2:
            raise ValueError("Missing or oversized Workbench source: " + name)
        return archive.read(name)

    changes = adapt(read)
    if gone := absent(archive):
        raise ValueError("Incomplete Workbench page, missing " + ", ".join(gone[:5]))
    if BUILD in names:
        meta = json.loads(read(BUILD))
        digest = hashlib.sha256(read(SERVER)).hexdigest()
        if meta.get("serverSha256") != digest:
            raise ValueError("Wrong serverSha256 in " + BUILD)
        if SERVER in changes:
            meta.update(motionBridge=BRIDGE, motionBridgeTarget="app/server.js",
                        originalServerSha256=digest, serverSha256=hashlib.sha256(changes[SERVER]).hexdigest())
            changes[BUILD] = (json.dumps(meta, indent=2) + "\n").encode()
    return changes
