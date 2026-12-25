"""Bone names of real 3D programs: what the old rules and the new rules for recognising a skeleton make of each set, and where they differ.
Call: python names.py [OLD_RIG.py]  (without it, motion_editor_rig.py of commit ebf50c3 is taken with `git show`; the new rules are ../../kimodo).
Needs: Python with numpy, and git with that commit in the repository."""
import sys, json, subprocess, tempfile, importlib.util
from pathlib import Path
if sys.argv[1:2] in (["-h"], ["--help"]):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/"kimodo"))
import motion_editor_rig as new, motion_asset_rig as asset
if len(sys.argv) > 1:
    old_file = Path(sys.argv[1]).resolve()
else:
    old_file = Path(tempfile.mkdtemp(prefix="names-"))/"old_editor_rig.py"
    old_file.write_bytes(subprocess.check_output(["git", "-C", str(REPO), "show", "ebf50c3:kimodo/motion_editor_rig.py"]))
spec = importlib.util.spec_from_file_location("old_editor_rig", old_file)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
def both(t):  # expand {s}/{S}/{w}
    out=[]
    for n in t:
        if any(k in n for k in ("{s}","{S}","{w}","{l}","{U}")):
            for S in ("Left","Right"): out.append(n.replace("{s}",S[0]).replace("{S}",S).replace("{w}",S.lower()).replace("{l}",S[0].lower()).replace("{U}",S.upper()))
        else: out.append(n)
    return out
sp=lambda s: s.split()
R={
"Mixamo":["mixamorig:"+n for n in sp("Hips Spine Spine1 Spine2 Neck Head HeadTop_End {S}Shoulder {S}Arm {S}ForeArm {S}Hand {S}HandIndex1 {S}UpLeg {S}Leg {S}Foot {S}ToeBase {S}Toe_End")],
"UE4":sp("root pelvis spine_01 spine_02 spine_03 clavicle_{l} upperarm_{l} upperarm_twist_01_{l} lowerarm_{l} lowerarm_twist_01_{l} hand_{l} neck_01 head thigh_{l} thigh_twist_01_{l} calf_{l} calf_twist_01_{l} foot_{l} ball_{l} ik_foot_root ik_foot_{l} ik_hand_root ik_hand_gun ik_hand_{l}"),
"Manny/MetaHuman":sp("root pelvis spine_01 spine_02 spine_03 spine_04 spine_05 clavicle_{l} clavicle_out_{l} clavicle_scap_{l} upperarm_{l} upperarm_correctiveRoot_{l} upperarm_bicep_{l} lowerarm_{l} lowerarm_correctiveRoot_{l} hand_{l} wrist_inner_{l} wrist_outer_{l} neck_01 neck_02 head thigh_{l} calf_{l} calf_knee_{l} calf_kneeBack_{l} foot_{l} ankle_bck_{l} ankle_fwd_{l} ball_{l} bigtoe_01_{l} indextoe_01_{l}"),
"Biped":["Bip001","Bip001 Pelvis","Bip001 Spine","Bip001 Spine1","Bip001 Spine2","Bip001 Neck","Bip001 Head","Bip001 HeadNub"]+["Bip001 {s} "+n for n in sp("Clavicle UpperArm Forearm Hand Finger0 Thigh Calf Foot Toe0 Toe0Nub")],
"CC4":["CC_Base_"+n for n in sp("BoneRoot Hip Pelvis {s}_Thigh {s}_Calf {s}_Foot {s}_ToeBase {s}_ToeBaseShareBone Waist Spine01 Spine02 NeckTwist01 NeckTwist02 Head {s}_Clavicle {s}_Upperarm {s}_Forearm {s}_Hand")],
"iClone old":sp("BoneRoot Hip Pelvis {s}_Thigh {s}_Calf {s}_Foot {s}_ToeBase Waist Spine01 Spine02 NeckTwist01 Head {s}_Clavicle {s}_Upperarm {s}_Forearm {s}_Hand"),
"Rigify DEF":["DEF-"+n for n in sp("spine spine.001 spine.002 spine.003 spine.004 spine.005 spine.006 pelvis.{s} shoulder.{s} upper_arm.{s} upper_arm.{s}.001 forearm.{s} hand.{s} thigh.{s} shin.{s} foot.{s} toe.{s}")],
"Rigify metarig":sp("spine spine.001 spine.002 spine.003 spine.004 spine.005 spine.006 pelvis.{s} shoulder.{s} upper_arm.{s} forearm.{s} hand.{s} thigh.{s} shin.{s} foot.{s} heel.02.{s} toe.{s}"),
"AutoRigPro":sp("root.x spine_01.x spine_02.x neck.x head.x shoulder.{l} arm_stretch.{l} forearm_stretch.{l} hand.{l} thigh_stretch.{l} leg_stretch.{l} foot.{l} toes_01.{l}"),
"MMD en":sp("center groove waist lower_body upper_body upper_body2 neck head shoulderP_{s} shoulder_{s} shoulderC_{s} arm_{s} arm_twist_{s} elbow_{s} wrist_{s} leg_{s} knee_{s} ankle_{s} toe_{s} leg_IK_{s} toe_IK_{s} ankle_D_{s} toe_EX_{s}"),
"MMD Cats":["Hips","Spine","Chest","Neck","Head"]+["{S} shoulder","{S} arm","{S} elbow","{S} wrist","{S} leg","{S} knee","{S} ankle","{S} toe"],
"VRoid":["J_Bip_C_"+n for n in sp("Hips Spine Chest UpperChest Neck Head")]+["J_Bip_{s}_"+n for n in sp("Shoulder UpperArm LowerArm Hand UpperLeg LowerLeg Foot ToeBase")],
"VRM roles":sp("hips spine chest upperChest neck head {w}Shoulder {w}UpperArm {w}LowerArm {w}Hand {w}UpperLeg {w}LowerLeg {w}Foot {w}Toes"),
"Daz G2":sp("hip pelvis abdomen abdomen2 chest neck head {l}Collar {l}Shldr {l}ForeArm {l}Hand {l}Thigh {l}Shin {l}Foot {l}Toe {l}BigToe"),
"Daz G8":sp("hip pelvis abdomenLower abdomenUpper chestLower chestUpper neckLower neckUpper head {l}Collar {l}ShldrBend {l}ShldrTwist {l}ForearmBend {l}Hand {l}ThighBend {l}ThighTwist {l}Shin {l}Foot {l}Metatarsals {l}Toe"),
"Daz G9":sp("hip pelvis spine1 spine2 spine3 spine4 neck1 neck2 head {l}_shoulder {l}_upperarm {l}_forearm {l}_hand {l}_thigh {l}_shin {l}_foot {l}_metatarsal {l}_toes"),
"Unity/Godot":sp("Hips Spine Chest UpperChest Neck Head {S}Shoulder {S}UpperArm {S}LowerArm {S}Hand {S}UpperLeg {S}LowerLeg {S}Foot {S}Toes"),
"HumanIK":sp("Reference Hips Spine Spine1 Spine2 Spine3 Neck Head {S}Shoulder {S}Arm {S}ArmRoll {S}ForeArm {S}ForeArmRoll {S}Hand {S}UpLeg {S}UpLegRoll {S}Leg {S}LegRoll {S}Foot {S}ToeBase"),
"HumanIK char prefix":["Character1_"+n for n in sp("Hips Spine Neck Head {S}Shoulder {S}Arm {S}ForeArm {S}Hand {S}UpLeg {S}Leg {S}Foot {S}ToeBase")],
"AdvancedSkeleton":sp("Root_M Spine1_M Spine2_M Chest_M Neck_M Head_M Scapula_{s} Shoulder_{s} Elbow_{s} Wrist_{s} Hip_{s} Knee_{s} Ankle_{s} Toes_{s} ToesEnd_{s}"),
"mGear":sp("spine_C0_pelvis_jnt neck_C0_head_jnt shoulder_{s}0_shoulder_jnt"),
"BVH collar":sp("Hips Chest Chest2 Neck Head {S}Collar {S}Shoulder {S}Elbow {S}Wrist {S}Hip {S}Knee {S}Ankle"),
"BVH collar toe (Xsens/MB)":sp("Hips Chest Chest2 Neck Head {S}Collar {S}Shoulder {S}Elbow {S}Wrist {S}Hip {S}Knee {S}Ankle {S}Toe"),
"Xsens":sp("Hips Chest Chest2 Neck Head {S}Shoulder {S}UpperArm {S}ForeArm {S}Hand {S}UpperLeg {S}LowerLeg {S}Foot {S}Toe"),
"SMPL":sp("pelvis spine1 spine2 spine3 neck head {w}_collar {w}_shoulder {w}_elbow {w}_wrist {w}_hand {w}_hip {w}_knee {w}_ankle {w}_foot"),
"SMPL short":sp("Pelvis Spine1 Spine2 Spine3 Neck Head {s}_Collar {s}_Shoulder {s}_Elbow {s}_Wrist {s}_Hand {s}_Hip {s}_Knee {s}_Ankle {s}_Foot"),
"SMPL maya m_avg":["m_avg_"+n for n in sp("Pelvis Spine1 Spine2 Spine3 Neck Head {s}_Collar {s}_Shoulder {s}_Elbow {s}_Wrist {s}_Hand {s}_Hip {s}_Knee {s}_Ankle {s}_Foot")],
"IsaacGym":sp("Pelvis Torso Spine Chest Neck Head {s}_Thorax {s}_Shoulder {s}_Elbow {s}_Wrist {s}_Hand {s}_Hip {s}_Knee {s}_Ankle {s}_Toe"),
"Kinect":sp("PELVIS SPINE_NAVAL SPINE_CHEST NECK HEAD CLAVICLE_{U} SHOULDER_{U} ELBOW_{U} WRIST_{U} HAND_{U} HIP_{U} KNEE_{U} ANKLE_{U} FOOT_{U}"),
"Roblox R15":sp("HumanoidRootPart LowerTorso UpperTorso Head {S}UpperArm {S}LowerArm {S}Hand {S}UpperLeg {S}LowerLeg {S}Foot"),
"cloth collar + clavicle+upperarm":sp("pelvis spine_01 spine_02 spine_03 neck_01 head clavicle_{l} collar_{l} upperarm_{l} lowerarm_{l} hand_{l} thigh_{l} calf_{l} foot_{l} ball_{l}"),
"cloth collar + shoulder+upperarm":sp("pelvis spine_01 spine_02 spine_03 neck_01 head shoulder_{l} collar_{l} upperarm_{l} lowerarm_{l} hand_{l} thigh_{l} calf_{l} foot_{l} toe_{l}"),
"cloth collar + shoulder+arm .L":sp("hips spine chest neck head shoulder.{s} collar.{s} arm.{s} forearm.{s} hand.{s} thigh.{s} shin.{s} foot.{s} toe.{s}"),
"cloth Collar long (old rule too)":sp("Hips Spine Chest Neck Head {S}Shoulder {S}Collar {S}Arm {S}ForeArm {S}Hand {S}UpLeg {S}Leg {S}Foot {S}ToeBase"),
"clavicle + shoulder helper, bicep":sp("pelvis spine_01 neck_01 head clavicle_{l} shoulder_{l} bicep_{l} elbow_{l} hand_{l} thigh_{l} calf_{l} foot_{l}"),
"ankle helper, foot, no toes":sp("pelvis spine_01 neck_01 head clavicle_{l} upperarm_{l} lowerarm_{l} hand_{l} thigh_{l} calf_{l} foot_{l} ankle_{l}"),
"ankle helper, foot, toe_01":sp("pelvis spine_01 neck_01 head clavicle_{l} upperarm_{l} lowerarm_{l} hand_{l} thigh_{l} calf_{l} foot_{l} ankle_{l} toe_01_{l}"),
"ankle, foot, ball, toe long":sp("Hips Spine Neck Head {S}Shoulder {S}UpperArm {S}LowerArm {S}Hand {S}UpperLeg {S}LowerLeg {S}Ankle {S}Foot {S}Toe"),
}
show=lambda m: {k:v for k,v in m.items()}
def cmp(o,n):
    ch=[f"{k}: {o.get(k,'-')} -> {n.get(k,'-')}" for k in new.ROLES if o.get(k)!=n.get(k)]
    return [c for c in ch if c.startswith("left") or not c.startswith("right")], sorted(new.REQUIRED-o.keys()), sorted(new.REQUIRED-n.keys())
for label,t in R.items():
    names=both(t)
    for where,f in (("godot/editor",lambda m:m.autodetect(names)),("asset",None)):
        if f: o,n=f(old),f(new)
        else:
            keep=asset.rig.autodetect
            n=asset._named(names); asset.rig.autodetect=old.autodetect; o=asset._named(names); asset.rig.autodetect=keep
        ch,mo,mn=cmp(o,n)
        print(f"{label:38s} {where:12s} missing {len(mo)}->{len(mn)} toes={n.get('lefttoes','-')} {'SAME' if not ch else ch}")
# with a hierarchy
def rigged(rows):
    names=[a for a,_ in rows]; return names,[names.index(p) if p else -1 for _,p in rows]
def tree(side): 
    s=side
    return [(f"clavicle_{s}","spine_01"),(f"upperarm_{s}",f"clavicle_{s}"),(f"lowerarm_{s}",f"upperarm_{s}"),(f"hand_{s}",f"lowerarm_{s}"),(f"thigh_{s}","pelvis"),(f"calf_{s}",f"thigh_{s}"),(f"foot_{s}",f"calf_{s}")]
base=[("pelvis",None),("spine_01","pelvis"),("neck_01","spine_01"),("head","neck_01")]
for label,extra in (("collar cloth on spine",lambda s:[(f"collar_{s}","spine_01"),(f"ball_{s}",f"foot_{s}")]),("collar cloth on neck",lambda s:[(f"collar_{s}","neck_01")]),("collar cloth on clavicle",lambda s:[(f"collar_{s}",f"clavicle_{s}")]),
    ("ankle helper under foot, no toes",lambda s:[(f"ankle_{s}",f"foot_{s}")]),("ankle helper under calf, no toes",lambda s:[(f"ankle_{s}",f"calf_{s}")])):
    names,parents=rigged(base+tree("l")+tree("r")+extra("l")+extra("r"))
    for who,m in (("old",old),("new",new)):
        try: new.indices(names,parents,m.autodetect(names)); r="ok "+m.autodetect(names)["leftfoot"]+" "+m.autodetect(names).get("leftshoulder","-")
        except ValueError as e: r="REFUSED "+str(e)[:110]
        print("tree",label,who,r)
def tree2(s): return [(f"shoulder_{s}","spine_01"),(f"upperarm_{s}",f"shoulder_{s}"),*[r for r in tree(s)[2:]],(f"collar_{s}","spine_01")]
names,parents=rigged(base+tree2("l")+tree2("r"))
for who,m in (("old",old),("new",new)):
    d=m.autodetect(names)
    try: new.indices(names,parents,d); r="ok"
    except ValueError as e: r="REFUSED "+str(e)[:110]
    print("tree2 shoulder+upperarm+cloth collar",who,d.get("leftshoulder"),d.get("leftupperarm"),r)
