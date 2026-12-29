"""A film as the source of motion_follow. The job starts the program that a person can start at a command line too (ruyi_motion_reference read), before
it fits. What was read stays in the job as readings.npz and can be used at once, whatever becomes of the fit: reading takes minutes, and nobody
should wait for it twice.

Standard library only: the server asks here before there is a job."""
from contextlib import contextmanager
import json
import math
import re

FILMS = (".mkv", ".mov", ".mp4", ".webm")     # what the reader opens
LARGEST = 128                                 # MiB, as for every input: a job works on a copy of its own
LONGEST = 120                                 # seconds, the 3600 frames of the longest take
PATIENCE = 3*3600                             # seconds. The longest film takes a busy computer an hour and a half; what takes twice as long hangs
NAME = "readings.npz"
COMMAND = "ruyi_motion_reference"


def is_film(name):
    return isinstance(name, str) and name.lower().endswith(FILMS)


def installed():
    """Whether the reader is here. The installation without models has none, and a folder with the bare source has none either."""
    from importlib.util import find_spec
    return all(map(find_spec, (COMMAND, "mediapipe")))


def admit(args, source, home, without):
    """What can be said about a film before there is a job. without: what this installation says about itself if it has no models."""
    name = args["source"]
    large = source(name, set(FILMS), math.inf).stat().st_size/1024**2
    if large > LARGEST:
        raise ValueError(f"{name} has {math.ceil(large)} MiB, and a film may have {LARGEST}. Cut it to the part that you need or save it smaller. Or read it at a command line, "
                         f"where this limit does not hold: python -m {COMMAND} read film.mp4 {NAME} --start 0 --seconds 20. Then put {NAME} into inbox and name it as source.")
    if without or not installed():
        raise ValueError(f"The component that reads a film is not installed. {without or 'Run Install.cmd of the public package again.'} Without it motion_follow takes the readings "
                         f"of a film, made on another computer with python -m {COMMAND} read.")
    if "previous" in args:
        source(args["previous"], {".npz"})
        there = fitted_to(args["previous"], home)
        raise ValueError("previous goes on with the readings that it was fitted to, and a film would be read anew. "
                         + (f"Give source={there} instead of the film, without read. " if there else "Give its readings as source instead of the film. ")
                         + "To read the film in another way leave previous out.")


def fitted_to(previous, home):
    """The readings that an earlier answer was fitted to: those that its request named, or those that its job read itself."""
    try:
        named = json.loads((home/previous).with_name("request.json").read_text("utf8"))["args"]["source"]
    except (OSError, KeyError, TypeError, ValueError):
        return None
    return f"{previous.rpartition('/')[0]}/{NAME}" if is_film(named) else named


def again(path):
    """What to do with the readings of a job that did not get to its end."""
    return (f"The film is read already: for other shots, notes or another effort give source={path} instead of the film, without read, and nothing is read twice. "
            "Name the film itself only to read another part of it or to cut it in another way.")


# ---- the words of the reader and of the report --------------------------------------------------------------------------

def words(text):
    """Advice that names the options of the command line, with the fields of a request instead."""
    return re.sub(r"--(start|seconds|cuts|crop)\b", r"read.\1", text)


def read_here(name):
    """Whether these readings come from a request. Whoever read a film at a command line goes on there."""
    return is_film(name) or name.startswith("jobs/")


def reworded(name, rows):
    """The rows of a report on these readings, with advice that their caller can follow."""
    if read_here(name):
        for row in rows:
            row["text"] = words(row["text"])


@contextmanager
def in_these_words(name):
    try:
        yield
    except ValueError as error:
        if not read_here(name) or words(str(error)) == str(error):
            raise
        raise ValueError(words(str(error))) from error


# ---- reading ------------------------------------------------------------------------------------------------------------

def command(film, target, part):
    """The same line that a person would write."""
    import sys
    listed = lambda values: ",".join(map(repr, values))  # noqa: E731
    options = [f"--{key}={part[key]!r}" for key in ("start", "seconds") if key in part]+[f"--{key}={listed(part[key])}" for key in ("cuts", "crop") if key in part]
    return [sys.executable, "-I", "-X", "utf8", "-m", COMMAND, "read", str(film), str(target), *options]


def facts(film):
    """About how many seconds the film has, or None where it does not say, its pictures per second and their width and height. The reader opens it here as it
    does later, so what it cannot read is told at once."""
    from ruyi_motion_reference.readings import cv2, video
    try:
        reader, rate = video(film)
    except ValueError:
        raise ValueError("This file cannot be opened as a film. Either it is none, or it has only sound and no pictures, or it was not copied to its end. Play it once, and save it "
                         "as an ordinary MP4 (H.264) if it plays.") from None
    try:
        seconds, aside = reader.get(cv2.CAP_PROP_FRAME_COUNT)/rate, reader.get(cv2.CAP_PROP_ORIENTATION_META) % 360
        size = tuple(int(reader.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        # A phone writes the picture as its sensor lies and notes how to hold it. A reader that does not follow the note sees everybody lying on their side.
        if aside and not reader.get(cv2.CAP_PROP_ORIENTATION_AUTO):
            raise ValueError(f"This film was taken with the phone held upright or upside down: its pictures lie turned by {aside:.0f} degrees in the file, and the reader would see a person "
                             "who lies on the side. Open it in the editor of the phone or the computer, save it as a new film, and use that one.")
    finally:
        reader.release()
    return seconds if math.isfinite(seconds) and seconds > 0 else None, rate, size


def possible(args, whole, rate, size):
    """Refuse what cannot come to an end before minutes are spent on reading. whole, rate, size: see facts."""
    import motion_follow
    part = args.get("read", {})
    (x, y, w, h), start = part.get("crop", (0, 0, 0, 0)), part.get("start", 0)
    if all(size) and (x+w > size[0] or y+h > size[1]):
        raise ValueError(f"read.crop is [x, y, width, height] and goes to {x+w} x {y+h}, but the picture of this film has {size[0]} x {size[1]} pixels. Keep x + width up to {size[0]} and "
                         f"y + height up to {size[1]}.")
    if whole is None:
        return
    left = whole-start
    if left < .05:
        raise ValueError(f"read.start is {start:g}, and the film has only about {whole:.1f} seconds. Begin earlier, or leave start out.")
    if "seconds" not in part and round(left*30) > LONGEST*30:
        raise ValueError(f"The film goes on for about {left:.1f} seconds, and {LONGEST} can be read at once. Say with read which part you need, e.g. "
                         f'"read": {{"start": {start:g}, "seconds": 20}}. For more of it send several requests.')
    if "shots" in args:
        return                                    # How long they are shows only from the readings.
    draft, seconds = args.get("effort", "final") == "draft", min(left, part.get("seconds", LONGEST))
    # As one shot, and every cut adds to it. The reader takes up to 40 pictures per second.
    cost = lambda t, draft: motion_follow.minutes(30*t, t*rate/math.ceil(rate/40), motion_follow.DRAFT if draft else 1., args.get("starts", 1 if draft else 2), False)  # noqa: E731
    most = motion_follow.MAX_MINUTES
    if cost(seconds, draft) > most:
        fits = next((t for t in range(int(seconds), 0, -1) if cost(t, draft) <= .8*most), None)
        ways = [f"effort draft, which takes about {cost(seconds, True):.0f} minutes" if not draft and cost(seconds, True) <= most else "",
                f'a shorter part of the film, e.g. "read": {{"start": {start:g}, "seconds": {fits}}}' if fits else "", "if the film has cuts, one shot after the other, first shots=[0]"]
        raise ValueError(f"To fit {seconds:.0f} seconds of film takes about {cost(seconds, draft):.0f} minutes or more, and other CPU jobs wait meanwhile. {most} are possible in one job. "
                         "Nothing was read yet. What works: "+"; or ".join(filter(None, ways))+".")


def shortness(got, left, asked, start=0):
    """What a person has to know about how much was read, or nothing. got: seconds that were read, left: those that the film has from the start on, or
    None, asked: those that the request named, or None. Where the rate changes, a file is only about as long as it says."""
    wanted = min(row for row in (left, asked, LONGEST) if row is not None)
    if left is not None and wanted-got > max(.5, .03*wanted):
        return (f"Only {got:.1f} of {wanted:.1f} seconds of the film could be read, and the take ends there: the file is cut off or damaged after that. Copy the film once more from where "
                "it came, or save it anew with a program that plays it to its end, and read that one.")
    if asked is None and got > LONGEST-.1 and (left is None or left < LONGEST-.5):
        return (f"Only {LONGEST} seconds of the film were read, because the file does not say how long it is. If it goes on after that, read the rest in another request with "
                f"read.start {start+LONGEST:g}.")
    return ""


class Watch:
    """The progress of a job for as long as its reader runs. motion_child asks twice a second whether the job was cancelled; this also passes on how
    far the reader is."""

    def __init__(self, progress, log, seconds):
        import time
        self.progress, self.log, self.seconds, self.told, self.clock = progress, log, seconds, None, time.monotonic
        self.began = self.clock()

    def check_cancel(self):
        getattr(self.progress, "check_cancel", lambda: None)()
        found = re.findall(r"\d+ pictures, ([\d.]+) s", self.log.read_text("utf8", errors="replace"))
        if not found or found[-1] == self.told:
            return
        self.told, done = found[-1], float(found[-1])
        if self.seconds and 0 < done <= self.seconds:
            left = (self.clock()-self.began)*(self.seconds-done)/done/60
            self.progress(f"reading the film: {done:.0f} of {self.seconds:.0f} s, about {max(1, round(left))} min left. Then the fit begins")
        else:
            self.progress(f"reading the film: {done:.0f} s of it are read")


def refusal(text, whole=None, start=0):
    """The reader ends with one sentence if it does not take a film, and with a traceback if something broke in it. Its libraries talk in between.
    whole: seconds of the film or None, start: where to begin."""
    from plugin import no_room
    said = [line.strip() for line in text.splitlines() if line.strip() and not re.match(r"\d+ pictures, |\[|[WIEF]\d{4} |(INFO|WARNING|ERROR): ", line.strip())]
    if not said or "Traceback (most recent call last)" in text:
        if full := no_room("No space left on device" in text):
            return "The program that reads the film broke off. "+full.strip()
        return ("The program that reads the film broke off, and log.txt of this job has its last words. Save the film once more as an ordinary MP4 (H.264), or read a shorter "
                "part of it with read.start and read.seconds.")
    if said[-1].startswith("No picture in this part"):
        return (f"No picture could be read from second {start:g} on. "+(f"The file says that the film has about {whole:.1f} seconds." if whole else "The file does not say how long the film is.")
                + (" Begin earlier with read.start." if start else "")+" If there have to be pictures, the file is cut off or damaged: copy it once more from where it came.")
    return words(said[-1])


def read(job, args, progress):
    """Read the film of a request into the job. Gives the path of the readings, which can be used from now on, and what shortness says about them."""
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    import motion_child
    import motion_credits
    import numpy as np
    from plugin import source
    film, part = source(args["source"], set(FILMS), LARGEST), args.get("read", {})
    progress("reading the film. This takes some minutes, the fit comes after it")
    whole, rate, size = facts(film)
    possible(args, whole, rate, size)
    start, asked = part.get("start", 0), part.get("seconds")
    left = None if whole is None else whole-start
    # Always with an end: a reader that comes to more than a take can hold refuses the whole film after all its work.
    limited = dict(part, seconds=asked or LONGEST)
    with tempfile.TemporaryDirectory(dir=job) as tmp:
        target, log = Path(tmp)/NAME, Path(tmp)/"said.txt"
        with log.open("wb") as said:
            try:
                motion_child.run(command(film, target, limited), timeout=PATIENCE, progress=Watch(progress, log, min(filter(None, (left, asked)), default=None)),
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=said, env=motion_child.environment(),
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired:
                raise ValueError(f"Reading the film took longer than {PATIENCE//3600} hours and was stopped. Read a shorter part of it with read.start and read.seconds.") from None
            except subprocess.CalledProcessError:
                text = log.read_text("utf8", errors="replace")
                print(text[-20000:], file=sys.stderr)
                raise ValueError(refusal(text, whole, start)) from None
        with np.load(target) as data:
            told = shortness(float(data["count"])/float(data["fps"]), left, asked, start)
        motion_credits.keep_readings(job, target)
        os.replace(target, job/NAME)
    path = f"jobs/{job.name}/{NAME}"
    if hasattr(progress, "ready"):
        progress.ready.append(dict(path=path))
        progress.kept = f"{told} {again(path)}".strip()
    return job/NAME, told


# ---- looking at the film ------------------------------------------------------------------------------------------------

def looking(args, job, frame):
    """How to see a frame that a report names: with a tool, and at a command line with the answer drawn into it."""
    asked, readings = args, f"jobs/{job.name}/{NAME}" if is_film(args["source"]) else args["source"]
    if readings.startswith("jobs/"):
        try:
            asked = json.loads((job.parent.parent/readings).with_name("request.json").read_text("utf8"))["args"]
        except (OSError, KeyError, TypeError, ValueError):
            pass                                  # The request of this job is what was given here.
    name, start = asked.get("source"), (asked.get("read") or {}).get("start", 0)
    if not is_film(name):
        name, start = "<the film>", 0
    n = round(30*start)+frame
    call = json.dumps(dict(source=name, start=max(0, n//30-1), seconds=2, frames=[n]))
    return (f"To look at a frame call kimodo_review with the film, e.g. for frame {frame}: {call}. It counts 30 frames per second from the beginning of the film"
            + (f", so add {round(30*start)}" if start else "")+f". At a command line python -m {COMMAND} pictures {name} {readings} look.jpg --frames {frame} --fitted jobs/{job.name}/drawn.npz "
            "also draws the answer into it and shows pixels.")
