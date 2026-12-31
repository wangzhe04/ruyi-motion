# 如意动作引擎 2.5.0 预览 1

- 这是预览版，版本号 `2.5.0-preview.1`，规则 63。已保存的动作仍按做它时的规则核对。用旧请求重做，结果可能和 2.4.0 不同。
- 在姿势里写 `"way":"auto"`，只给手的位置或看哪里，骨盆、躯干和脚由引擎补上，需要时会踮脚、弯腰、蹲下、单膝跪、迈步或转脚。也可以写 `stand`、`tiptoe`、`bend`、`squat`、`kneel` 指定做法。做了什么、没做成的原因在 `result.keys.ways`。
- 两只手拿同一件东西时，`way` 也能替你找身体：两手相距 0.9 米以内，弯腰、起身都跟着两只手走。走路出发和到达的姿势只写骨盆站哪，引擎补上前倾，脚留在原处。
- 写了 `steps` 而那个步数会让腿够不着时，引擎多走一步把脚收拢。步数够用时照写的走。
- 提示直接给数：够不到时写明躯干要前倾几度，或骨盆往哪边移几厘米（两只手只给一个移法，前面有家具挡着就不给）；手陷进箱子时给出该写的坐标；脚跟必须抬起时不再劝你踩平，并说明想踩平要把骨盆往后移多少；东西自己飞走时点名哪些姿势漏写了手。
- 姿势通过后，把同一个 `motion_keyframe` 请求加上 `"between":{"text":"…"}` 再发一次，模型补出姿势之间的自然动作，手、脚、步子和拿着的东西留在原位。过不了检查就少用一些，或交回原来那版。见 `result.keys.between`。
- `kimodo_status` 可加 `view="focus"`，先看没达到的目标、互相冲突的写法、帧号和下一步。`view="edits"` 给出试算过的改法。
- `kimodo_review` 可加 `quick=true`，几张关键画面直接随回答返回，不用 Blender。再加 `film=true` 另出 MP4。
- 修好了看图和重新评分里手持物的角度：剑、杯子这类细长的东西会在拳头里倾斜，以前没算进去，能画歪 50 度以上，也会误报穿模。导出的动作和物体文件一直是对的。旧作品重新看图或评分也会按正确的角度来。
- `graspFit` 试算抓握：从架子上托盒子（`pickup`、`delayLift`、`draw`、`restage`），单手捏持（`pinch`）。原稿保留，只有试算合格的才给出完整的建议稿。
- 建议稿可以用 `shortRequest` 原样再交一次，不用抄回整份请求。只在同一个工作区里有效。
- 规则 62 在给出抓握建议前，按手的三角面检查接物的手有没有切进盒子。只查盒形，每四分之一帧查一次，不改已有作品的判定。
- 坐下时可试算坐深（`layers.seatFit`）和手放腿上（`layers.lapFit`），写 `"seatFit":"linkedHands"` 两样一起算。已经靠住的椅背会保住，试算不合格就不采用。
- `taskChecks` 单独核对你点名的要求：手碰到哪、身体碰到哪、脚踩在哪、坐没坐上、走了几步、朝向、过门和相对位置。它和互动分是两回事。
- 新增检查：手切进另一只手或手臂，手或手臂挡在路上，端着的东西撞上障碍物，脚底相对支撑面移动，膝盖长时间低于地面，坐垫穿过臀部。
- 规则 63 会量两只手的皮肤是不是都贴着同一件跟着走的东西。双手端着箱子走时，不再提示「手臂没摆」。箱子放在两只朝上的手掌里，或夹在两掌之间，不再说「没东西抓住」。用手背托、手沿着扶手滑过，仍照常提醒。原来的 `score` 不受影响。
- 两腿长时间穿在一起，而左脚大部分时间在右脚的右边时，报告会说明两种可能：人转了身而脚没跟着迈，就在前一个姿势写 `move=turn`；否则核对 `leftFoot` 和 `rightFoot` 是否写反。它还写出那一帧人的左边是哪个方向，不再劝你把脚分开。
- `lockFeet` 遇到另一只脚站稳时，把拖步改成抬脚迈步。承重的脚不动，记在 `carries` 里。
- `motion_find` 按一句话找现成的动作配方和范例。另装真人动作包后也能找真人动作，安装包里不含这个动作包。
- 新增九个范例：双手把箱子搬到身后的桌上、把地上的箱子放到齐胸高的架子上、端起杯子喝一口再放回、捡起杯子放到桌上、握着杯把拾杯、单腿站立抓脚踝拉伸、手指环握脚踝、单膝跪地擦地、下高车后走向车尾。
- 可选的 NVIDIA 加速和多任务并行默认关闭。
- 每秒动画的求解用时和 2.4.0 的对比见发布说明。

# Ruyi Motion Engine 2.5.0 Preview 1

- This is a preview, version `2.5.0-preview.1`, rules 63. Saved motions are still checked by the rules they were made with. Making an old request again may give a different result than 2.4.0.
- Write `"way":"auto"` in a pose and give only where a hand goes or where to look. The engine adds pelvis, trunk and feet, and goes on tiptoe, bends, squats, kneels, steps or turns the feet where people would. `stand`, `tiptoe`, `bend`, `squat` and `kneel` ask for one way. `result.keys.ways` says what was done, and why something was not.
- `way` also finds the body when both hands are on one thing, up to 0.9 m apart: it bends and rises with the two of them. Where a walk starts and ends, write only where the pelvis stands. The engine adds the lean and the feet stay.
- With `steps`, one more step closes the feet where the written number would overreach. Where the number is enough it is kept.
- Notes give the number to write: how many degrees the trunk has to lean for a hand that stays short, or by how much the pelvis has to move (one move for both hands, none where furniture stands in the way), the place for a hand inside a box, how far back the hips have to go for a flat foot where the heel has to come up, and which poses left the hands out when a thing flies off by itself.
- When the poses pass, send the same `motion_keyframe` request with `"between":{"text":"…"}`: a model draws natural movement between them, and hands, feet, steps and held things keep their places. If a check fails, less of it is used, or the take of the poses alone comes back. See `result.keys.between`.
- `kimodo_status` takes `view="focus"` for missed goals, conflicting fields, frames and the next step, and `view="edits"` for changes that were tried.
- `kimodo_review` takes `quick=true` and returns a few key pictures in the answer, without Blender. Add `film=true` for an MP4.
- Pictures and scores of a finished motion now show held things at their true angle. A long thing such as a sword or a cup leans in the fist, which was left out before: it could be drawn more than 50 degrees askew and be reported as going through the body. The delivered motion and object files were right all along. Older motions are shown right as well when you look at them again.
- `graspFit` tries out grips: taking a box from a shelf on the palm (`pickup`, `delayLift`, `draw`, `restage`) and a pinch with one hand (`pinch`). The original stays. Only a trial that passes gives a complete proposal.
- Send a proposal again with its `shortRequest` instead of copying the whole request. It works in the same studio only.
- Before a grip is proposed, rules 62 check the triangles of the receiving hand against boxes. Boxes only, every quarter frame. The verdict on existing work does not change.
- Sitting down can try the depth of the seat (`layers.seatFit`) and hands on the thighs (`layers.lapFit`), or both together with `"seatFit":"linkedHands"`. A back that already leans on the backrest is kept, and a trial that fails is not used.
- `taskChecks` test what you name: where a hand or the body touches, where a foot stands, whether the seat carries, the number of steps, facing, doorways and relative places. They are separate from the interaction score.
- New checks: a hand cutting into the other hand or arm, a hand or arm in the way of something, a carried thing hitting an obstacle, a sole moving over its support, a knee below the floor for some time, a seat through the hips.
- Rules 63 measure whether the skin of both hands is at one thing that goes along. A box carried with both hands no longer brings the note that the arms do not swing, and a box on two upturned palms or between two palms is no longer said to be held by nothing. The back of a hand and hands that slide along a rail are still told. The original `score` does not change.
- When the legs go through each other for a second or more with the left foot mostly on the right side of the right one, the report names both causes: hips that turned while the feet stayed, which need `move=turn` on the pose before, or `leftFoot` and `rightFoot` exchanged. It gives the person's own left at that frame and no longer says to set the feet farther apart.
- `lockFeet` turns a drag into a step when the other foot stands. A foot that carries the body stays and is listed in `carries`.
- `motion_find` finds recipes and examples by a sentence. With the separate pack of recordings it finds those too. The package does not hold that pack.
- Nine new examples: a box carried with both hands to the table behind, a box from the floor onto a chest-high shelf, a cup lifted to the lips and put back, a cup from the floor to the table, a mug picked up by its handle, a standing ankle stretch, fingers wrapped around the ankle, wiping the floor on one knee, and leaving a high car towards its rear.
- The optional NVIDIA helper and jobs side by side are off by default.
- The release notes compare the time per second of animation with 2.4.0.
