"""What has to be right before anything else runs. Says one thing to do, in Chinese and English. Standard library only, so that it can still speak
where nothing else starts."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import sys

BASE = Path(__file__).resolve().parent
LONGEST = 90                                   # characters of this folder. The longest name in it has 156, with what Python adds, and Windows stops at 260


def place(base=BASE):
    """The folder itself. MediaPipe and OpenCV cannot open their files where a name has other letters than English ones."""
    text = str(base)
    if not text.isascii():
        return (f"安装路径里有中文或其它非英文字符：{text}\n请把整个文件夹移到只含英文字母、数字和空格的路径，例如 D:\\RM，再运行一次。",
                "The path of this folder has characters other than English letters and digits. Move the whole folder to a path such as D:\\RM and run this again.")
    if len(text) > LONGEST:
        return (f"安装路径太长（{len(text)} 个字符，最多 {LONGEST}）。请移到短一些的路径，例如 D:\\RM。",
                f"The path of this folder is too long (at most {LONGEST} characters). Move it to a short path such as D:\\RM.")
    return None


def writable(base=BASE):
    probe = base/f".write-{os.getpid()}"
    try:
        probe.mkdir()
        probe.rmdir()
    except OSError:
        return ("没有权限在这个文件夹里写文件。请不要放在 Program Files、网络共享或只读的位置，移到例如 D:\\RM。",
                "No permission to write in this folder. Do not keep it in Program Files, on a network share or in a read-only place. Move it to a path such as D:\\RM.")
    return None


def version(name):
    """File version of a system library as (major, minor)."""
    api, path = ctypes.WinDLL("version"), str(Path(os.environ.get("SystemRoot", r"C:\Windows"))/"System32"/name)
    size = api.GetFileVersionInfoSizeW(path, None)
    data, found, length = ctypes.create_string_buffer(size or 1), ctypes.c_void_p(), ctypes.c_uint()
    if not size or not api.GetFileVersionInfoW(path, 0, size, data) or not api.VerQueryValueW(data, "\\", ctypes.byref(found), ctypes.byref(length)):
        return 0, 0
    top = ctypes.cast(found, ctypes.POINTER(ctypes.c_uint32))[2]
    return top >> 16, top & 0xffff


def loads(*names):
    try:
        for name in names:
            ctypes.WinDLL(name)
    except OSError:
        return False
    return True


def system():
    """What Windows has to bring along."""
    if not loads("msvcp140.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll", "concrt140.dll", "vcruntime140_1.dll") or version("msvcp140.dll") < (14, 40):
        return ("这台电脑缺少微软 VC++ 运行库，或版本太旧。请先双击 RuyiMotion 文件夹里的 VC_redist.x64.exe 安装（需要管理员权限），再运行一次。",
                "The Microsoft VC++ runtime is missing or too old. Run VC_redist.x64.exe in the RuyiMotion folder first (needs administrator rights), then run this again.")
    if not loads("mfplat.dll", "mfreadwrite.dll", "mf.dll"):
        return ("这台电脑缺少 Windows 媒体组件，多见于 Windows N 或 KN 版。请在「设置 -> 可选功能」里添加「媒体功能包」，重启后再运行一次。",
                "Windows media components are missing, as in the N and KN editions. Add the Media Feature Pack under Settings, Optional features, restart, and run this again.")
    return None


def occupied(base=BASE):
    """Another copy of the engine is registered on this computer and still there. Two would write into each other's jobs."""
    registry = Path(os.environ.get("RUYI_TOOLBOX_HOME") or Path.home()/".ruyi-toolbox")/"components"
    try:
        python = Path(json.loads((registry/"kimodo.json").read_text("utf-8-sig"))["run"]["command"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    # The same folder can have two names, through a junction or a drive letter of its own.
    if not python.exists() or python.resolve() == (base/"runtime/python.exe").resolve():
        return None
    old = python.parents[1]
    return (f"这台电脑上登记的还是另一份动作引擎：{old}\n请先双击那个文件夹里的 Unregister.cmd，再运行一次。它只取消登记，不会删除作品。\n下载期间还想用旧版：先运行 Prepare.cmd，准备好以后再运行旧的 Unregister.cmd 和新的 Register.cmd。",
            f"Another copy of the engine is still registered on this computer: {old}\nRun Unregister.cmd in that folder first, then run this again. It only takes back the registration and deletes nothing.\nTo keep the old one in use while the new one is downloaded, run Prepare.cmd first, and then Unregister.cmd of the old and Register.cmd of the new folder.")


def light(base=BASE):
    """Is this the installation without models? Its list of models is there and empty."""
    try:
        return json.loads((base/"models.json").read_text("utf8")) == {}
    except (OSError, ValueError):
        return False


def files(base=BASE):
    missing = [name for name in (*(() if light(base) else ("models/hub",)), "models.json", "plugin.py", "install.py") if not (base/name).exists()]
    if missing:
        return (f"文件不完整，缺少 {', '.join(missing)}。请重新完整解压，公开安装包还要再运行一次 Prepare.cmd。",
                f"Files are missing: {', '.join(missing)}. Extract the whole ZIP again. With the public package run Prepare.cmd again as well.")
    return None


def problem(base=BASE):
    """The first thing that is wrong, as one sentence in each language, or None."""
    return place(base) or system() or writable(base) or files(base)


if __name__ == "__main__":
    if found := problem():
        print("\n"+"\n\n".join(found)+"\n")
        sys.exit(1)
    if shutil.disk_usage(BASE).free < 5*1024**3:
        print("提醒：这个磁盘剩余不到 5 GB，作品可能存不下。\nLess than 5 GB are free on this drive.\n")
