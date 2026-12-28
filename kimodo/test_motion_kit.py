"""Named places of cars, doors and chairs: what a request with names becomes, on either side and anywhere in the scene."""
import copy
import json
import math
import unittest

from jsonschema import Draft202012Validator, validate

import motion_fit
import motion_keys
import motion_kit
import motion_kits
import motion_readback
import plugin

BOTH = ["left-foot@ground", "right-foot@ground"]
SCHEMA = plugin.TOOLS["motion_keyframe"]["inputSchema"]


def request(kit=None, **more):
    """Somebody takes the handle of a closed door."""
    return dict(dict(kits=[kit or dict(preset="sedan")], poses=[
        dict(frame=0, support=BOTH, pelvis=dict(position=["handle-outside+0.4", 1., "handle-outside-0.3"], yawDegrees=-50), head=dict(lookAt="handle-outside")),
        dict(frame=12, support=BOTH, leftHand=dict(anchor="handle-outside")),
        dict(frame=24, support=BOTH, leftHand=dict(anchor="handle-outside")),
        dict(frame=40, support=BOTH, leftHand=dict(relax=True))]), **more)


class KitTests(unittest.TestCase):
    def test_guide_lists_real_places_and_defaults_for_every_preset_and_kind(self):
        for name in motion_kits.PRESETS.keys() | motion_kits.DEFAULTS.keys():
            with self.subTest(kit=name):
                reply = plugin.call("motion_guide", dict(kit=name))
                self.assertTrue(reply["readOnly"])
                self.assertLess(len(json.dumps(reply, ensure_ascii=False)), 3000)
                kit = motion_kit.Kit(dict(preset=reply["preset"]))
                self.assertEqual(reply["kind"], kit.kind)
                if name in motion_kits.PRESETS:
                    self.assertEqual(reply["preset"], name)
                if name in motion_kits.DEFAULTS:
                    self.assertEqual(reply["measures"], motion_kits.DEFAULTS[name])
                self.assertEqual(reply["measures"], kit.measures)
                self.assertEqual({k: row[0] for k, row in reply["places"].items()}, {k: row["position"] for k, row in kit.anchors.items()})
                self.assertIn("side=right", reply["side"])
                self.assertIn("y up", reply["axes"])
        car = plugin.call("motion_guide", dict(kit="pickup"))
        self.assertEqual(car["places"]["handle-outside"][1:], ["grip bar", "door"])
        self.assertIn("seat", car["places"]["seat"][1])
        self.assertEqual(car["places"]["step"][1], "step")
        self.assertEqual(car["measures"]["seatHeight"], .88)
        self.assertEqual(car["units"], {"default": "metres", "*Degrees": "degrees", "doorKilograms": "kg",
                                        **dict.fromkeys(("frame", "flap", "grab", "slides", "tail"), "0/1")})
        self.assertEqual(plugin.call("motion_guide", dict(kit="ladder"))["units"]["rungs"], "count")
        with self.assertRaisesRegex(ValueError, "unknown.*house-door.*suv.*vehicle"):
            plugin.call("motion_guide", dict(kit="zzz"))

    def test_unknown_names_point_to_the_kit_guide(self):
        for tools in (plugin.LISTED, plugin.shorter().shown, plugin.hosted().shown):
            self.assertIn("kit", tools["motion_guide"]["inputSchema"]["properties"])
            self.assertIn("motion_guide", tools["motion_keyframe"]["inputSchema"]["properties"]["kits"]["description"])
        scene = motion_kit.Scene(dict(kits=[dict(preset="chair"), dict(name="car", preset="suv")]))
        with self.assertRaisesRegex(ValueError, 'motion_guide {"kit":"suv"}'):
            scene.find("car-zzz", "leftHand")
        for spec in (dict(preset="suv", measures=dict(xx=1)), dict(preset="suv")):
            args = request(spec)
            args["poses"][1]["leftHand"] = dict(anchor="zzz")
            with self.assertRaises(ValueError) as caught:
                plugin.call("motion_keyframe", args)
            self.assertIn('motion_guide {"kit":"suv"}', plugin.shorter().refused("motion_keyframe", caught.exception))

    def test_guide_answers_the_kit_and_the_other_questions(self):
        for workbench in (True, False):
            with self.subTest(workbench=workbench):
                query = dict(kit="door", topics=["kits"], contract="motion_guide", fields=["kit"])
                reply = plugin.call("motion_guide", query, workbench=workbench)
                self.assertEqual(reply["preset"], "house-door")
                self.assertEqual(reply["topics"][0]["topic"], "kits")
                Draft202012Validator(reply["fields"]["kit"]).validate("door")
                self.assertEqual(reply["places"]["handle"][2], "door")
                self.assertIn("contract", query)

    def test_missing_place_in_fit_points_to_the_named_kit(self):
        scene = motion_kit.Scene(dict(kits=[dict(name="a", preset="suv"), dict(name="a-b", preset="chair")]))
        poses = [dict(frame=4, leftHand=dict(anchor="a-b-handle"))]
        with self.assertRaisesRegex(ValueError, 'motion_guide {"kit":"chair"}'):
            motion_fit.without_missing(dict(poses=poses), scene, [])

    def test_a_request_without_names_is_not_touched(self):
        plain = dict(poses=[dict(frame=0, pelvis=dict(position=[0, 1, 0])), dict(frame=9, leftHand=dict(position=[.3, 1, .3]))])
        self.assertIs(motion_kit.expand(plain), plain)

    def test_names_become_numbers_contacts_solids_and_a_door(self):
        args = request()
        validate(args, SCHEMA)
        before = copy.deepcopy(args)
        plain = motion_kit.expand(args)
        self.assertEqual(args, before)
        self.assertNotIn("kits", plain)
        # What comes out is a request that anybody could have written.
        validate(dict(plain, obstacles=plain["obstacles"][:1]), SCHEMA)
        motion_keys.validate(plain)
        self.assertEqual(json.loads(json.dumps(motion_kit.expand(plain))), json.loads(json.dumps(plain)))
        at = {pose["frame"]: pose for pose in plain["poses"]}
        kit = motion_kit.Kit(dict(preset="sedan"))
        x, y, z = kit.anchors["handle-outside"]["position"]
        self.assertEqual(at[0]["pelvis"]["position"], [round(x+.4, 6), 1., round(z-.3, 6)])
        self.assertEqual(at[0]["head"]["lookAt"], [round(x, 6), round(y, 6), round(z, 6)])
        hand, door = at[12]["leftHand"], next(row for row in plain["objects"] if row["name"] == "door")
        self.assertEqual(hand["space"], "door")
        row, size = kit.anchors["handle-outside"], math.hypot(*kit.anchors["handle-outside"]["palm"])
        for a, b, c, palm in zip(hand["position"], door["origin"], (x, y, z), row["palm"]):
            self.assertAlmostEqual(a+b, c-(row["thick"]+motion_kit.FLESH)*palm/size, places=5)
        self.assertTrue({"thumb", "fingers"} <= hand.keys())
        self.assertEqual([(c["joint"], c["object"], c["startFrame"], c["endFrame"]) for c in plain["contacts"]], [("left-hand", "door", 12, 25)])
        self.assertTrue({"seat", "sill", "roof-edge", "door-leaf"} <= {row["name"].split("-2")[0] for row in plain["obstacles"]})
        # The hand opens in front of the handle before it closes on it, and after it lets go.
        self.assertEqual(sorted(at), [0, 8, 12, 24, 28, 40])
        for frame in (8, 28):
            self.assertEqual(at[frame]["support"], BOTH)
            self.assertGreater(at[frame]["leftHand"]["position"][0], hand["position"][0]+.03)
            self.assertLess(at[frame]["leftHand"]["fingers"]["index"], .3)

    def test_what_is_written_beside_a_name_wins(self):
        args = request()
        args["poses"][1]["leftHand"].update(fingers="open", offset=[0, .02, 0])
        args["poses"][2]["leftHand"].update(offset=[0, .02, 0])
        at = {pose["frame"]: pose for pose in motion_kit.expand(args)["poses"]}
        self.assertEqual(at[12]["leftHand"]["fingers"], "open")
        self.assertAlmostEqual(at[12]["leftHand"]["position"][1], motion_kit.expand(request())["poses"][2]["leftHand"]["position"][1]+.02, places=5)

    def test_a_right_side_is_the_mirror_image(self):
        left, right = (motion_kit.expand(row) for row in (request(), motion_fit.mirror(request(dict(preset="sedan", side="right", steering="right")))))
        twin = motion_fit.mirror(left)
        self.assertEqual(sorted(p["frame"] for p in right["poses"]), sorted(p["frame"] for p in twin["poses"]))
        for one, two in zip(right["poses"], twin["poses"]):
            for key in ("pelvis", "rightHand"):
                if "position" in one.get(key, {}) and key != "pelvis":
                    for a, b in zip(one[key]["position"], two[key]["position"]):
                        self.assertAlmostEqual(a, b, places=5)
                    for a, b in zip(one[key].get("thumb", ()), two[key].get("thumb", ())):
                        self.assertAlmostEqual(a, b, places=5)
        for one, two in zip(right["obstacles"], twin["obstacles"]):
            self.assertEqual(one["name"], two["name"])
            for key in ("boxMin", "boxMax", "from", "to"):
                for a, b in zip(one.get(key, ()), two.get(key, ())):
                    self.assertAlmostEqual(a, b, places=5)
        # The door still opens away from the car.
        door = right["objects"][0]
        import motion_drive
        moved = motion_drive.at([dict(door, keys=[dict(frame=0, degrees=40*door["mechanism"]["opens"])])], "door", 0, [0, 0, -1])
        self.assertLess(moved[0], door["origin"][0]-.5)

    def regrips(self, one, other, gap):
        """The keys of the left hand from its last frame on one place to its first on the other, that many frames later."""
        poses = [dict(frame=0, support=BOTH, pelvis=dict(position=["handle-outside+0.4", 1., "handle-outside-0.3"]))]
        poses += [dict(frame=f, support=BOTH, leftHand=dict(anchor=place)) for f, place in ((20, one), (30, one), (30+gap, other), (42+gap, other))]
        plain = motion_kit.expand(dict(kits=[dict(preset="sedan")], poses=poses+[dict(frame=60+gap, support=BOTH)]))
        return [(row["frame"], row["leftHand"]) for row in plain["poses"] if "leftHand" in row and 30 <= row["frame"] <= 30+gap]

    def test_a_hand_that_goes_straight_to_the_next_place_has_the_time_for_it(self):
        """Fitted to a longer car, 8 frames became 9: one pose after the wheel, one before the door, and one frame between them for 21 cm."""
        for one, other in (("release", "pull"), ("wheel-left", "release"), ("wheel-top", "release")):
            fastest = []
            for gap in range(8, 17):
                keys = self.regrips(one, other, gap)
                with self.subTest(one=one, other=other, gap=gap):
                    self.assertGreaterEqual(min(b[0]-a[0] for a, b in zip(keys, keys[1:])), 4, keys)
                    self.assertEqual([keys[0][0], keys[-1][0]], [30, 30+gap])
                    self.assertEqual(keys[-2][0], 26+gap)                    # It still comes to the next place open and from in front of it.
                if one == "release":                                         # Both on the door, so their numbers can be compared.
                    fastest.append(max(math.dist(a[1]["position"], b[1]["position"])/(b[0]-a[0]) for a, b in zip(keys, keys[1:])))
            self.assertEqual(fastest, sorted(fastest, reverse=True))
            if fastest:
                self.assertLess(fastest[-1], .6*fastest[0])
        # With time enough it also leaves the first place the way it came.
        self.assertEqual([f for f, _ in self.regrips("release", "pull", 24)], [30, 34, 50, 54])

    def test_twice_mirrored_is_the_same_and_words_stay_words(self):
        args = motion_kit.expand(request())
        self.assertEqual(json.loads(json.dumps(motion_fit.mirror(motion_fit.mirror(args)))), json.loads(json.dumps(args)))

    def test_a_kit_stands_where_it_is_put(self):
        plain, there = motion_kit.expand(request()), motion_kit.expand(request(dict(preset="sedan", position=[3., .1, -2.], yawDegrees=30.)))
        a, b = plain["poses"][0]["pelvis"]["position"], there["poses"][0]["pelvis"]["position"]
        door, other = plain["objects"][0], there["objects"][0]
        self.assertAlmostEqual(math.dist(a, door["origin"]), math.dist(b, other["origin"]), places=4)
        self.assertAlmostEqual(there["poses"][2]["leftHand"]["position"][1], plain["poses"][2]["leftHand"]["position"][1], places=5)
        motion_keys.validate(there)

    def test_errors_say_what_to_write(self):
        for change, text in (
                (lambda a: a["poses"][1].update(leftHand=dict(anchor="door-knob")), "no kit has a place 'door-knob'. Known: "),
                (lambda a: a["poses"][1].update(leftHand=dict(anchor="pull", position=[0, 1, 0])), "takes anchor or position, not both"),
                (lambda a: a["poses"][1].update(leftHand=dict(position=[0, 1, 0], hover=.1)), "offset and hover belong to an anchor"),
                (lambda a: a["poses"][0]["pelvis"].update(position=["sill*2", 1, 0]), "cannot read 'sill\\*2'"),
                (lambda a: a.update(kits=[dict(preset="sedan", measures=dict(seatheight=.5))]), "unknown seatheight. A vehicle has .*seatHeight"),
                (lambda a: a.update(kits=[dict(preset="sedan", measures=dict(roofEdgeHeight=.8))]), "at least 0.5 below roofEdgeHeight"),
                (lambda a: a.update(objects=[dict(name="door", origin=[0, 0, 0], keys=[dict(frame=0, degrees=0)])]), "is a part of a kit, which says where it is"),
                (lambda a: a.pop("kits"), "names a place, but the request has no kits"),
                (lambda a: a.update(obstacles=[dict(name="seat", boxMin=[0, 0, 0], boxMax=[1, 1, 1])]), "seat belongs to a kit already")):
            args = request()
            change(args)
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                motion_keys.validate(args)

    def test_grips_keep_the_flesh_of_the_palm_off_the_bar(self):
        """A bar runs along the palm, not through its bones, and the palm looks at it. A flat hand lies on the skin of the door."""
        for name, thick, gap in (("handle-outside", .012, motion_kit.FLESH), ("pull", .012, motion_kit.FLESH), ("door-edge", .02, motion_kit.FLESH),
                                 ("wheel-left", .016, motion_kit.FLESH), ("door-panel", 0., motion_kit.FLAT)):
            for side, hand in (("left", "leftHand"), ("right", "rightHand")):
                with self.subTest(name, side=side):
                    spec = dict(preset="sedan", side=side, steering=side)
                    kit = motion_kit.Kit(spec)
                    args = dict(kits=[spec], poses=[dict(frame=0), dict(frame=9, **{hand: dict(anchor=name)})])
                    limb = motion_kit.expand(args)["poses"][-1][hand]
                    row = kit.anchors[name]
                    origin = kit.parts[row["part"]]["origin"] if "part" in row else (0., 0., 0.)
                    place = kit.way([p-o for p, o in zip(row["position"], origin)])
                    off, size = [p-q for p, q in zip(place, limb["position"])], math.hypot(*limb["palm"])
                    self.assertAlmostEqual(math.hypot(*off), thick+gap, places=4)
                    self.assertAlmostEqual(sum(a*b for a, b in zip(off, limb["palm"]))/size, thick+gap, places=4)
        # What the author writes about the palm or the wrist replaces both.
        limb = motion_kit.expand(request(poses=[dict(frame=0), dict(frame=9, leftHand=dict(anchor="pull", palm="inward"))]))["poses"][-1]["leftHand"]
        self.assertEqual((limb["palm"], "thumb" in limb), ("inward", False))

    def test_own_solids_and_parts_follow_the_rules_of_a_request(self):
        block = dict(name="block", boxMin=[0, 0, 0], boxMax=[1, 1, 1])
        part = dict(name="lid", origin=[0, 0, 0])
        for spec, text in ((dict(solids=[dict(block, soft=9)]), "9 is greater than the maximum of 0.3"),
                           (dict(solids=[dict(name="post", shape="capsule", radius=-.2, **{"from": [0, 0, 0], "to": [0, 1, 0]})]), "kits.solids"),
                           (dict(solids=[dict(name="block", boxMin="abc", boxMax=[1, 1, 1])]), "kits.solids"),
                           (dict(solids=[dict(block, boxMax=[-1, 1, 1])]), "kits.solids"),
                           (dict(parts=[dict(part, mechanism=dict(kilograms=-5))]), "kits.parts"),
                           (dict(parts=[dict(part, mechanism=dict(kind="slider", path=[[0, 0, 0]]))]), "kits.parts"),
                           (dict(parts=[dict(part, axis=[0, 0, 0], mechanism=dict(kind="slider"))]), "axis")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                motion_kit.expand(dict(kits=[dict(preset="custom", **spec)], poses=[dict(frame=0), dict(frame=9)]))
        # Together no more solids than a request may have, or what is stored could not be read again.
        with self.assertRaisesRegex(ValueError, "solids, and a request takes 64"):
            motion_kit.expand(dict(kits=[dict(preset="sedan", **({"name": f"car{k}", "position": [5*k, 0, 0]} if k else {})) for k in range(4)], poses=[dict(frame=0), dict(frame=9)]))

    def test_a_rear_door_that_was_measured_stays_as_measured(self):
        points = [dict(name=n, position=p) for n, p in (("seat", [.37, .52, 0]), ("handle-outside", [.94, .86, -.55]), ("hinge", [.85, .9, .85]), ("door-edge", [.855, .9, -.62]), ("ground", [.9, 0, 0]))]
        front, rear = (motion_kit.Kit(dict(preset="sedan", row=row, sockets=dict(points=points))).measures for row in ("front", "rear"))
        for name in ("hingeAhead", "doorLength", "handleHeight"):
            self.assertAlmostEqual(front[name], rear[name], places=4)
        self.assertEqual(rear["pedalsAhead"], motion_kits.REAR["pedalsAhead"])

    def test_a_ladder_keeps_its_rails_and_all_of_its_rungs(self):
        kit = motion_kit.Kit(dict(preset="ladder", measures=dict(rungs=30)))
        names = {row["name"] for row in kit.solids}
        self.assertTrue({"rail", "rail-far", "rung1", "rung30"} <= names)
        with self.assertRaisesRegex(ValueError, "rungs 80"):
            motion_kit.Kit(dict(preset="ladder", measures=dict(rungs=80)))

    def test_every_preset_is_sound(self):
        Draft202012Validator.check_schema(SCHEMA)
        for name, row in motion_kits.PRESETS.items():
            with self.subTest(name):
                plain = motion_kit.expand(dict(kits=[dict(preset=name)], poses=[dict(frame=0), dict(frame=9)]))
                motion_readback.validate(plain.get("obstacles", ()), [thing["name"] for thing in plain.get("objects", ())])
                kit = motion_kit.Kit(dict(preset=name))
                self.assertLessEqual(set(row["measures"]), set(motion_kits.DEFAULTS[row["kind"]]))
                for anchor in kit.anchors.values():
                    self.assertTrue(all(math.isfinite(v) for v in anchor["position"]))
                    self.assertIn(anchor["grip"], motion_kits.GRIPS)
                self.assertLessEqual(len(kit.solids), 28)
        for spec in (dict(preset="sedan", row="rear"), dict(preset="van", row="rear", measures=dict(slides=1)), dict(preset="sedan", side="right")):
            self.assertNotIn("wheel-left", motion_kit.Kit(spec).anchors)

    def test_a_car_measured_in_the_game_engine(self):
        known = motion_kit.Kit(dict(preset="compact"))
        names = "ground", "seat", "sill", "handle-outside", "hinge", "roof-edge", "wheel", "wheel-top", "pull", "floor", "belt"
        places = {name: known.anchors[name]["position"] for name in names if name in known.anchors}
        places["seat"] = [places["seat"][0], places["seat"][1]-motion_kits.SIT, places["seat"][2]]
        # The same points in the space of an Unreal model: centimetres, x ahead, y right, z up, its origin somewhere under the car.
        points = [dict(name="Socket_"+name.title().replace("-", "_"), position=[(z-1.1)*100, -(x+.9)*100, (y+.2)*100]) for name, (x, y, z) in places.items()]
        kit = motion_kit.Kit(dict(preset="sedan", sockets=dict(points=points, engine="unreal")))
        for name in ("seatHeight", "sillHeight", "handleHeight", "hingeAhead", "roofEdgeHeight", "wheelHeight", "wheelAhead", "wheelRadius", "pullHeight", "seatInset"):
            self.assertAlmostEqual(kit.measures[name], known.measures[name], places=2, msg=name)
        for name in ("handle-outside", "pull", "roof-edge"):
            self.assertLess(math.dist(kit.anchors[name]["position"], known.anchors[name]["position"]), .002)
        with self.assertRaisesRegex(ValueError, "unknown bonnet. Use .*handle-outside"):
            motion_kit.Kit(dict(preset="sedan", sockets=dict(points=[dict(name="seat", position=[0, 0, 0]), dict(name="bonnet", position=[1, 0, 0])])))

    def test_a_thing_of_ones_own(self):
        own = dict(preset="custom", name="hatch", anchors={"rim": dict(position=[0, 1, 0], part="lid", grip="edge", out=[0, 1, 0])},
                   parts=[dict(name="lid", origin=[0, 1, .5], axis=[1, 0, 0], mechanism=dict(kind="hinge", kilograms=8, lengthMetres=.5, limit=80))],
                   solids=[dict(name="lid-leaf", boxMin=[-.3, .98, 0], boxMax=[.3, 1, .5], object="lid")])
        args = dict(kits=[own], poses=[dict(frame=0, support=BOTH, rightHand=dict(anchor="hatch-rim")), dict(frame=30, support=BOTH, rightHand=dict(anchor="hatch-rim"))])
        validate(args, SCHEMA)
        plain = motion_kit.expand(args)
        self.assertEqual(plain["objects"][0]["name"], "hatch-lid")
        self.assertEqual(plain["obstacles"][0]["object"], "hatch-lid")
        self.assertEqual(plain["contacts"][0]["object"], "hatch-lid")

    def test_sizes_that_nobody_can_build_are_told_and_do_not_crash(self):
        part = lambda **more: dict(preset="custom", parts=[dict(dict(name="lid", origin=[0, 1, 0]), **more)])  # noqa: E731
        for kit, text in (
                (part(mechanism=dict(kind="slider", path=[[0, 0, 0], [0, 0, 0], [0, 0, 1]])), "path has the same place twice in a row"),
                (part(mechanism=dict(path=[[0, 0, 0], [0, 0, 1]])), "path is the rail of a slider"),
                (dict(preset="sedan", measures=dict(doorKilograms=-5)), "doorKilograms -5, 'door' of the sedan.mechanism.kilograms is -5, allowed are 0.1 to 5000"),
                (dict(preset="sedan", measures=dict(openDegrees=0)), "'door' of the sedan.mechanism.limit is 0"),
                (dict(preset="ladder", measures=dict(rungRadius=0)), "'rung1' of the ladder.radius is 0")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                motion_kit.expand(request(None, kits=[kit], poses=[dict(frame=0), dict(frame=9)]))
            with self.subTest("fit "+text), self.assertRaisesRegex(ValueError, text):
                motion_fit._sound("kits[0]", kit)

    def test_what_comes_out_of_kits_is_a_request_that_the_engine_takes(self):
        for name in motion_kits.PRESETS:
            with self.subTest(name):
                validate(motion_kit.expand(dict(kits=[dict(preset=name)], poses=[dict(frame=0), dict(frame=9)])), SCHEMA)
        validate(motion_kit.expand(request()), SCHEMA)
        many = [dict(frame=2*k, support=BOTH) for k in range(158)]
        with self.assertRaisesRegex(ValueError, "poses: with those in which a hand opens .* there are 161 key poses, and a request takes 160"):
            motion_kit.expand(request(poses=[*many, dict(frame=330, leftHand=dict(anchor="handle-outside")), dict(frame=345, leftHand=dict(anchor="handle-outside"))], frames=370))

    def test_one_measured_point_of_a_back_door_counts_from_a_back_door(self):
        usual = motion_kit.Kit(dict(preset="sedan", row="rear")).measures
        points = [dict(name=name, position=place) for name, place in dict(seat=[.4, .52, 0], ground=[.9, 0, 0], hinge=[.88, .9, .70]).items()]
        one = motion_kit.Kit(dict(preset="sedan", row="rear", sockets=dict(points=points))).measures
        self.assertAlmostEqual(one["hingeAhead"], .70, places=3)
        self.assertAlmostEqual(one["hingeAhead"]-one["doorLength"], usual["hingeAhead"]-usual["doorLength"], places=3)

    def test_offset_and_hover_need_a_place_that_they_belong_to(self):
        """Nothing reads them beside a position, so a request that has them there would lose half of what it says."""
        for spec in (dict(rightHand=dict(position=[-.2, 1.2, .3], offset=[0, .3, 0])), dict(leftHand=dict(position=[.2, 1.2, .3], hover=.1)),
                     dict(leftFoot=dict(position=[.1, 0, 0], offset=[0, 0, .2])), dict(pelvis=dict(position=[0, 1, 0], offset=[0, .1, 0])),
                     dict(rightHand=dict(relax=True, offset=[0, .3, 0]))):
            for kits in ({}, dict(kits=[dict(preset="chair")])):
                with self.subTest(spec=spec, kits=kits), self.assertRaisesRegex(ValueError, r"poses\[1\]\..*offset and hover belong to an anchor"):
                    motion_keys.validate(dict(poses=[dict(frame=0), dict(frame=20, **spec)], **kits))


if __name__ == "__main__":
    unittest.main()
