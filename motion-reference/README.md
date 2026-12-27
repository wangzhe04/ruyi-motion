# 参考动作与 Blender 工程

**中文** · [English](README_EN.md)

可选的单人动作处理组件。按任务启动，任务结束即退出。运行时使用本地 MediaPipe、OpenCV、Blender 4.5 的 bpy 和 FFmpeg。CPU 可以运行，无需另装 Blender 桌面版或 CUDA。安装过程需要下载较大的二进制包，请预留数 GB 空间。

已有骨架动画可走 [动作引擎的资产导入入口](../kimodo/ASSETS.md)，直接读取 FBX、Blender、glTF、BVH 或采样 UE 序列，保留完整骨架路径。这里的 `ruyi.motion.v1` 仍用于 15 点代理和视频审片。

## Windows 安装

在本仓库根目录用 PowerShell 执行，需先安装 uv。脚本在组件目录建立 Python 3.11 的独立环境，完成自检后登记。省略 `-Register` 可以只安装和自检。

```powershell
.\motion-reference\scripts\install.ps1 -Register
```

登记在 `~/.ruyi-toolbox/components/motion-reference.json`，也支持 `RUYI_TOOLBOX_HOME`。如意版本需要识别 `worker` 类型。重新打开工作台，在设置的扩展组件里确认已启用。更换安装路径后重新登记。停用可通过工作台开关，取消登记可执行以下命令。

```powershell
.\motion-reference\.venv\Scripts\python.exe -I -m ruyi_motion_reference unregister
```

## 使用

让 Agent 调用 `motion_build`，把结果写入新的工作区子目录。输入为单人全身 MP4、WebM、Kimodo 原始 NPZ 或上次生成的 motion.json。相机固定、手脚无遮挡效果较好。多人物、明显剪辑、镜头移动、手指、面部和转身遮挡不适合本组件。姿态模型可能误认主体或左右侧，请看对比视频确认。

```json
{"path":"refs/wave.mp4","dest":"motions/wave-01","description":"左手挥动两次","fps":24,"start":0,"seconds":4,"step":6,"passes":2,"rig":"reference","focusSeconds":0.5}
```

- `animation.blend` 包含可编辑的分段人形、15 根骨骼、材质灯光、正交相机、Action、时间标记和视频序列编辑器里的相对路径对比片。渲染使用 3D 场景。时间轴与视频按同一帧率推进，打开时停在选定帧。
- `review.mp4` 为 768×384 的无声双画面 H.264。右侧为 Cycles 渲染。左侧在输入是视频时为对齐的原片，输入是轨迹时为同一动作的侧面骨架，左肢青色、右肢橙色，并画出脚跟、脚掌和脚尖。NPZ 含 `global_rot_mats` 时，两侧的脚都按脚踝关节逐帧转动，可以看脚底是否放平；没有时右侧的脚随小腿转，不能据此判断接触。任务目录里有 `scene.npz`（`corners` 为 盒数×帧×8×3，`points` 为 物体数×帧×3，米，Y 向上，与输入同坐标）时，两侧都画出障碍盒的线框和物体原点的菱形，画在人后面。移动时请把四个文件放在同一个目录。
- 动作引擎审一段 NPZ 时会先自己画好 `review.mp4` 和 `sheet.png`（960×480，真实皮肤和物件），并在 `request.json` 里写 `"film":"given"`。这时本组件不再渲染，只做带关节的 `animation.blend`、`motion.json` 和 `report.json`，`silhouetteIoU` 为 null，`summary.body` 为 `skin`。
- `motion.json` 保存归一化到躯干长度 0.52 的三维轨迹，Z 向上，X 向右。单目深度只作估计。animation.blend 用固定骨长和四元数关键帧烘焙，可按目标角色比例复用。
- `report.json` 记录每帧的源时间、误差最大的关节、目标减投影的屏幕偏移（向右、向下为正）、低置信度关节、轮廓 IoU 和汇总。重新使用轨迹时，轮廓参照为骨架线条。与视频分割 IoU 不可直接比较。

视频解码按标称帧率定位，变帧率视频可能漂移。最多 240 帧。长时间遮挡、主体置信度不足、输入异常会中断。渲染和输入数据先放在工作台建立的临时目录。组件不执行输入脚本，也不打开来历不明的 .blend 文件。把原始视频和人物动作当作敏感素材管理。

## 给 motion_follow 读视频

引擎的 `motion_follow` 照着视频复刻完整骨架动作，需要先读出每一张画面。下面的命令直接在组件环境里运行，不经过工作台，也不改变 `ruyi.motion.v1` 协议。

```powershell
.\motion-reference\.venv\Scripts\python.exe -m ruyi_motion_reference read clip.mp4 readings.npz
.\motion-reference\.venv\Scripts\python.exe -m ruyi_motion_reference pictures clip.mp4 readings.npz look.jpg --frames 45,46,60
```

- `read` 写出不重复的画面、剪辑点、四遍人体读数（跟踪、单张、镜像、放大）、人体轮廓、双手，以及手持镜头的晃动，还有整张画面的大小和每张画面的背景有没有跟上。可以用 `--start`、`--seconds` 取一段，`--crop x,y,宽,高` 裁掉边框（此后的像素都按裁下的画面算），`--cuts 3.2,7.5` 指定剪辑点在原视频里的秒数（`--start` 之前的不算），`--passes` 减少遍数（`near` 要有另一遍先找到人，不能单独用），`--no-hands` 不读手。一次最多 120 秒。整段都没找到人时报错，不写文件。
- 每张画面的时刻取自视频文件，手机和录屏的可变帧率也对得上。个别时刻重复的画面略过；超过二十分之一没写清时刻就拒绝，先用 `ffmpeg -i in.mp4 -vf fps=30 out.mp4` 转成固定帧率。
- `pictures` 把点名的帧并排存成一张图，画出读到的骨架和像素刻度，供填写备注时查位置。加上 `--fitted jobs\<id>\drawn.npz` 会把 `motion_follow` 的答案也画上去：粗的橙线和蓝线是读数，细的黄线和绿线带圆点是拟合结果，橙和黄是本人的左侧；圆点旁的数字是离镜头近多少米，和 `depth` 备注的 `middle`、`end` 同义；左上角写出拟合的骨盆和胸口朝向。报告点名的每一帧都能打开；那一帧没有自己的画面时，图上注明用的是哪一张（`still the picture of …` 表示视频在这里重复了前一张画面，拟合仍照常往前走，不要照着它改姿势）。`--part x,y,宽,高` 放大一块，刻度仍按整张画面的像素计，量手脚位置时用。左侧肢体橙色，右侧蓝色。
- 组件不下载模型。安装目录里有 heavy 模型时用它，没有时用 full，输出的 `model` 写明是哪一个，读数文件里的 `model` 也记着。

## 长距离动作审片

Kimodo 预览按左右髋、肩的中点归一化 15 关节代理。G1 的头是辅助显示点。原始 NPZ 的骨架、轨迹和世界坐标均保留。不要把归一化预览的画面距离当成工程内的米数。

镜头按全片所有关节的投影范围取景，角色高度约占画面 70-80%。原地动作使用固定正交相机；位移动作使用平滑的水平跟拍，相机保持同一高度和缩放，不跟随垂直起跳，右侧画面绘有地面网格便于观察位移和脚滑。三维骨架/Kimodo 输入使用片头朝向的三分之四前方视角（俯视约 15°）；视频输入仍沿用原参考构图，只做平移和缩放。视频输入的左右画面和误差测量使用同一套中心点；轨迹输入左侧的侧面骨架有自己的中心点。非视频（骨架/NPZ/JSON）且水平位移超过 2 米时，参考侧左下角绘有俯视轨迹，实心圆表示当前帧。

在 `report.json` 查看 `summary.framing`（`fixed` 或 `tracking`）与 `pathInset`。`motion.json` 的 `view` 为 `[u, v, span, yaw, pitch]`（前两项是投影中心，`span` 为正交尺度，后两项是弧度朝向）；跟拍时 `viewCenters` 记录逐帧相机目标点的世界坐标，其 Z 恒定，第三方绘制工具应结合 `view[2]` 与朝向使用。移动镜头不能证明脚跟、手指或衣物没有穿模，需回到目标角色复核。

## 视频左右身份与转身

0.2.0 沿用 `ruyi.motion.v1` 和原请求参数。`kimodo_review` 处理单人全身视频时，默认 `facing="auto"`。若片头朝向明确，可指定 `front`（人物面向相机）或 `back`（人物背向相机）。提示只锚定取样片段开始处的左右身份。肩线和髋线连续收窄、再向相反方向展开时，朝向可以随动作改变。片头约 0.25 秒内看不清正背时不会把提示强加到后面的动作。建议裁到正背可辨的起点，或换成四肢清晰的斜前方机位。

自动模式根据整段可见的肩髋投影和时间连续性修正突发的成对标签交换。屈膝的相对深度只用于降低矛盾样本的权重。短缺帧仍先接受原有遮挡检查，再做局部平滑。单目深度、交叉手脚、宽衣服、镜像视频和镜头切换都可能误导左右判断。持续遮挡仍会返回 `occluded_body` 或 `person_not_tracked`，指定朝向不能补出看不见的动作。

视频输出在 `motion.json` 和 `report.json` 的 `summary` 里各记一份 `facingEvidence`。旧任务、NPZ 和复用已有轨迹的 JSON 任务可能没有该字段，不能据此认定左右正确。

- `requested` 为用户选择。`initialFacing` 为 `front`、`back` 或 `unknown`，记录片头采用的假设。
- `status` 为 `estimated` 时采用自动估计，`guided` 时已使用片头提示，`ambiguous` 时证据冲突或较迟，`side_view` 时持续侧身或正背线索不足。若为 `ambiguous`，先对照画面里的单侧动作核实片头朝向，再决定是否改用显式提示。
- `reviewRequired` 表示应重点复核左右、遮挡或转身。即使为假，仍须人工确认用于交付的素材。`unreliableFrames` 统计无法稳妥读取肩髋方向的帧。`correctionFrames` 与 `sideCorrections` 相同，统计最终实际交换左右标签的帧。0.1.0 的计数不包含片头提示触发的整体交换，因此不可跨版本比较该值或把它作为正确率。`projectionCrossings` 统计估计的正背投影过渡次数，不能推导精确转角。

## 给已有角色套动作

在 Blender 4.5 的偏好设置中从磁盘安装 [blender_import.py](blender_import.py) 并启用，或者在文本编辑器中运行此脚本一次。在工程副本中选择本地 FK 骨架对象，切到对象模式，使用 File → Import → Ruyi Motion 选择 `motion.json`。插件按肘线和膝线估计朝向、按腿部骨长估计尺度，逐帧烘焙到新 Action，并更新场景帧率及区间。导入的是提取的轨迹，原工程中的稀疏关键帧保存在 animation.blend。

支持如意命名和简单 Mixamo FK 命名，允许 `mixamorig:` 前缀。请使用静止姿态、无 Action、无 NLA、无驱动、无约束的副本。复杂控制器、非标准继承、手指和扭转骨需要另行适配。插件只在 Blender 中读取用户手选的 JSON，不会把已有工程交给后台处理。

## 回归

在干净的 Python 3.11 构建环境安装 setuptools 82 和 pip 后，可在此目录离线生成单独的 worker wheel。以下命令省略运行依赖的下载，离线包仍须另备 `pyproject.toml` 列出的固定依赖。

```powershell
python -I -m pip wheel --no-build-isolation --no-deps --no-index --wheel-dir .\dist .
python -I -m pip install --no-index --no-deps --force-reinstall .\dist\ruyi_motion_reference-0.3.6-py3-none-any.whl
python -I -m ruyi_motion_reference selfcheck
```

在独立测试环境安装后，按下列命令测试。已安装旧版的用户应在更新后重新登记。

```powershell
cd motion-reference
.\.venv\Scripts\python.exe -I -m unittest discover -s tests -v
```

用原创的 22 关节合成动作跑真实 Cycles、MP4 编码、视频检测、动作复用及插件导入。四种 NPZ 骨架的结构测试只使用合成数组。这里不包含 Kimodo 模型、推理代码、训练集或第三方角色。来源与格式见 [Kimodo](https://github.com/nv-tlabs/kimodo)。发布带有第三方二进制包的离线版前请单独核对各项许可。

### 同源视频复评

使用独立安装 0.1.0、0.2.0 的两个运行时。先按 [Godot 校准项目说明](../kimodo/EDITORS.md) 从授权的五段动作生成测试角色，再在仓库根目录运行下列命令。两个输出目录都必须是新目录。第二步从旧目录复制经过摘要核对的同一批 MP4 和投影真值，使用新版工作进程重新提取和渲染，不运行旧目录里的脚本。

```powershell
& $pythonV1 -I -B -X utf8 kimodo\verify_motion_capture.py --extended --showcase 'D:\Review\Five\Godot' --editor $godot --ffmpeg $ffmpeg --output 'D:\Review\CaptureV1'
& $pythonV2 -I -B -X utf8 kimodo\verify_motion_capture.py --baseline 'D:\Review\CaptureV1' --output 'D:\Review\CaptureV2'
```

每版执行 8 次独立作业，覆盖正面、44° 斜面、88° 遮挡侧面和背面走路，两段相反方向穿过侧身的快转，指定正面和重复自动提取。快转使用原始 Turn 动作，以两帧为步长同步采集角色和真值，输出 30 fps。独立重复要求 `motion.json` 摘要一致，同一个请求再重放时要求沿用原回执。

`metrics.json` 逐帧对齐髋中点，整段只校准一次投影躯干尺度。所有 14 个非根关节都参与误差计算，包括低置信度填补点。时序误差为预测与真值之差的一阶和二阶差分向量长度的平均值，分别以像素/帧、像素/帧² 表示。`identitySwitches` 只统计相邻且均可比较的两帧中，肩髋同时反向的判定是否改变。相机投影不明确的转身过渡不会被算作错误切换。

严格复评要求可比较帧中没有肩髋同时反向，正确保留两个方向的转身，持续遮挡仍应被拒绝。正面自动提取的平均误差须至少下降 40%，以躯干长度 20% 为容差的命中率须至少增加 25 个百分点。其余成功片段允许 1 像素平均误差和 3 个百分点命中率的波动，速度、加速度误差都须改善。这组门槛仅用于上述原创角色和固定片段，不能作为真人视频、单个手脚、绝对深度或三维精度的承诺。

`tests/test_identity.py` 另外模拟逐个位置的一帧错误交换，以及固定随机种子的 300 段匀速、400 段变速半圈旋转。每段给坐标叠加噪声并随机交换约十二分之一帧的标签。变速组覆盖 24、25、30、60 fps 和两个转向。任一错过的转身都必须触发人工复核。该压力测试只检查姿态点后处理，不代表摄像头检测成功率。
