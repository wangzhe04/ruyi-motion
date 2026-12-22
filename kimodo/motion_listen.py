"""Read the beat, the accents and the pauses of a sound file, and how strongly each word of a speech is said. numpy and scipy only.

The beat is found the way a listener does it: where the spectrum suddenly gets richer something starts, the pace is the time after which such starts
come again, and the beats are the even path through the strongest of them. People tap to the drum and the bass. A hi-hat fills far more of the
spectrum than a kick, so without weighing the low tones the beat would lie on the cymbal between two beats.
"""
import math
from pathlib import Path

RATE, HOP, WINDOW = 22050, 256, 1024
SCHEMA_ID = "ruyi.motion.listen.v1"
DRUM, BASS = 6, .65                          # bands up to about 450 Hz, and their share in what counts as a start where they are to be heard
SLOWEST, FASTEST, USUAL = 50., 210., 118.     # beats per minute, and the pace that people tap when several would do
WORD = dict(type="object", additionalProperties=True, required=["text", "startMs", "endMs"])
DESCRIPTION = ("Listen to a WAV for a motion: bpm, the seconds of every beat with its strength, the likely first beats of the bars, single loud accents and pauses. CPU, a few seconds. Give beats to `tempo` of "
               "motion_keyframe and place poses on beat or count. With the words of a speech tool it tells how strongly each word is said: give those words to `speech`. "
               "confidence below .3 means that there is no steady beat. If people would tap twice as fast or half as fast, ask again with that bpm. otherPhase is there when much happens between the beats: "
               "if the beat is on the wrong side, write tempo {bpm, firstBeatSeconds} with its number. Poll kimodo_status.")
PROPERTIES = dict(
    source=dict(type="string", minLength=1, maxLength=512, description="A PCM or float .wav inside the studio: inbox/<file>.wav, up to 10 minutes."),
    bpm=dict(type="number", minimum=SLOWEST, maximum=FASTEST, description="The pace if you know it. It is only refined then."),
    beatsPerBar=dict(type="integer", minimum=2, maximum=12, description="Default 4."),
    words=dict(type="array", minItems=1, maxItems=400, items=WORD, description="[{text, startMs, endMs}] of a speech in this file."))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    """Mono sound at 22050 Hz, about -1 to 1."""
    import warnings
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")               # unknown chunks, as speech tools write them
            try:
                rate, data = wavfile.read(str(path), mmap=True)
            except ValueError:
                rate, data = wavfile.read(str(path))      # 24 bit cannot be mapped.
    except Exception as error:                             # noqa: BLE001 - the reader fails in many ways on a broken header
        raise ValueError(f"This is not a WAV that can be read ({error}). Convert it to 16 bit PCM.") from None
    _require(8000 <= rate <= 192000 and data.size, "The WAV needs 8000 to 192000 samples a second and some sound.")
    # Before anything is turned into numbers that take eight times the room.
    _require(len(data)/rate <= 605., "The file is longer than 10 minutes. Cut out the part that the motion needs.")
    if data.dtype.kind == "u":
        data = data.astype(float)/128.-1.
    elif data.dtype.kind == "i":
        data = data.astype(float)/float(2**(8*data.dtype.itemsize-1))
    else:
        data = np.clip(np.nan_to_num(np.asarray(data, float), posinf=0., neginf=0.), -8., 8.)
    data = data.mean(axis=1) if data.ndim > 1 else data
    _require(len(data)/rate >= .3, "The file is shorter than a third of a second.")
    step = math.gcd(int(rate), RATE)
    return resample_poly(data, RATE//step, int(rate)//step) if rate != RATE else data


def bands(sound):
    """Loudness of 40 bands that get wider upwards, (times, 40), on a scale like that of the ear."""
    import numpy as np
    padded = np.pad(sound, (WINDOW//2, WINDOW))
    count = 1+(len(padded)-WINDOW)//HOP
    window, out = np.hanning(WINDOW), []
    mel = lambda f: 2595.*np.log10(1.+f/700.)  # noqa: E731
    edges = 700.*(10.**(np.linspace(mel(40.), mel(9000.), 42)/2595.)-1.)
    bins = np.fft.rfftfreq(WINDOW, 1./RATE)
    shape = np.stack([np.clip(np.minimum((bins-a)/(b-a), (c-bins)/(c-b)), 0., None) for a, b, c in zip(edges, edges[1:], edges[2:])], axis=1)
    for start in range(0, count, 4096):
        ids = np.arange(start, min(count, start+4096))[:, None]*HOP+np.arange(WINDOW)
        out.append(np.abs(np.fft.rfft(padded[ids]*window, axis=1))**2 @ shape)
    return np.log1p(np.concatenate(out)*20.)


def onsets(loud):
    """How much starts at every moment."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    before = maximum_filter1d(loud, 3, axis=1)                    # a voice that glides is no new start
    rise = np.maximum(0., loud[2:]-before[:-2]).mean(axis=1)
    rise = np.r_[0., 0., rise]
    rise = rise-gaussian_filter1d(rise, RATE/HOP*.5)
    scale = np.std(rise) or 1.
    return np.maximum(0., rise)/scale


def starts(loud, wide=None):
    """How much starts at every moment, the low tones first, and the low tones alone with how much there is of them, 0 to 1."""
    import numpy as np
    # The ear of a dancer: loudness goes with the cube root of the energy, so that a hiss is not half as loud as a drum down there.
    deep = np.cbrt(np.expm1(loud[:, :DRUM])/20.)
    low = onsets(deep)
    there = float(np.clip(np.percentile(np.maximum(0., deep[2:]-deep[:-2]).mean(axis=1), 99)/2., 0., 1.)) if len(deep) > 2 else 0.
    return (1.-BASS*there)*onsets(loud[:, :wide])+BASS*there*low, low, there


def rival(places, strength):
    """How much happens half way between the beats, against what happens on them: 0 nothing, 1 as much."""
    import numpy as np
    if len(places) < 5:
        return 0.
    heard = lambda at: np.array([strength[max(0, int(i)-3):int(i)+4].max(initial=0.) for i in at])  # noqa: E731
    on, between = np.median(heard(places)), np.median(heard((places[1:]+places[:-1])/2.))
    return float(np.clip(between/max(on, 1e-9), 0., 1.5))


def pace(strength, given=None):
    """(beats a minute, how sure, 0 to 1). The onsets are compared with themselves, later by one, two, three and four beats."""
    import numpy as np
    second = RATE/HOP
    size = int(2**math.ceil(math.log2(2*len(strength))))
    spectrum = np.fft.rfft(strength-strength.mean(), size)
    alike = np.fft.irfft(spectrum*np.conj(spectrum), size)[:len(strength)]
    if alike[0] <= 0:
        return given or 0., 0.
    alike = alike/alike[0]*len(strength)/np.maximum(len(strength)-np.arange(len(strength)), len(strength)/4)
    tempi = np.arange(SLOWEST, FASTEST+.05, .1) if given is None else np.linspace(given*.96, given*1.04, 121)
    score, seen = np.zeros(len(tempi)), np.zeros(len(tempi))
    lags = np.arange(len(alike))
    for k, weight in ((1, 1.), (2, .9), (3, .55), (4, .8)):
        lag = 60./tempi*second*k
        value = np.interp(lag, lags, alike, right=0.)
        score += weight*value
        seen += weight*(lag < len(alike)*.75)
    score = score/np.maximum(seen, 1.)
    liked = np.exp(-.5*(np.log2(tempi/USUAL)/.9)**2) if given is None else 1.
    best = int(np.argmax(np.maximum(score, 0.)*liked))
    return float(tempi[best]), float(np.clip(score[best]*1.6, 0., 1.))


def track(strength, bpm, tight=100.):
    """Places of the beats: the path that hits strong starts and keeps its step."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    step = 60./bpm*RATE/HOP
    local = gaussian_filter1d(strength, max(1., step/32.))
    best, back = local.copy(), np.full(len(local), -1)
    window = np.arange(-int(round(2*step)), -max(1, int(round(step/2)))+1)
    cost = -tight*np.log(-window/step)**2
    for i in range(len(local)):
        ids = i+window
        ok = ids >= 0
        if ok.any():
            total = best[ids[ok]]+cost[ok]
            k = int(total.argmax())
            if total[k] > 0:
                best[i], back[i] = local[i]+total[k], ids[ok][k]
    tail = max(0, len(best)-int(1.2*step))
    at, path = tail+int(best[tail:].argmax()), []
    while at >= 0:
        path.append(at)
        at = int(back[at])
    path = np.array(path[::-1])
    # Beats of nothing at both ends are no beats.
    heard = np.array([strength[max(0, i-3):i+4].max() for i in path])
    strong = np.flatnonzero(heard > .3*np.median(heard[heard > 0]) if (heard > 0).any() else heard > 0)
    return path[strong[0]:strong[-1]+1] if len(strong) else path


def octave(body, bpm):
    """Half or double the pace when the drums say so: every second beat is hardly there, or as much happens between the beats as on them.

    body are the starts in the lower bands, where drums and voices are and a ticking cymbal is not."""
    import numpy as np
    heard = lambda at: np.array([body[max(0, int(i)-3):int(i)+4].max(initial=0.) for i in at])  # noqa: E731
    for _ in range(2):
        places = track(body, bpm)
        if len(places) < 8:
            return bpm
        on, between = heard(places), heard((places[1:]+places[:-1])/2.)
        full = max(1e-9, float(np.mean(np.sort(on)[len(on)//2:])))
        halves = sorted((float(np.mean(on[::2])), float(np.mean(on[1::2]))))
        if bpm/2 >= SLOWEST+4 and halves[0] < .3*halves[1] and bpm > 96:
            bpm /= 2
        elif bpm*2 <= FASTEST-6 and np.median(between) > .62*full and bpm < 104:
            bpm *= 2
        else:
            return bpm
    return bpm


def exact(places, strength):
    """Seconds of the beats, finer than the steps of the analysis: at the top of the start next to each, then drawn to an even step."""
    import numpy as np
    out = []
    for i in places:
        a, b = max(1, i-3), min(len(strength)-1, i+4)
        k = a+int(strength[a:b].argmax()) if b > a else i
        if strength[k] <= 0 or not 0 < k < len(strength)-1:
            out.append(float(i))
            continue
        x, y, z = strength[k-1:k+2]
        bend = x-2*y+z
        out.append(k+(.5*(x-z)/bend if bend < 0 else 0.))
    out = np.array(out)*HOP/RATE
    if len(out) >= 6:
        # A machine keeps its step. Then the straight line through all beats is truer than each of them.
        k = np.arange(len(out))
        line = np.polyval(np.polyfit(k, out, 1), k)
        if np.abs(out-line).max() < .035:
            return line, True
    return out, False


def sounding(sound):
    """Loudness at every step of the analysis, 0 to 1, and the pauses in seconds."""
    import numpy as np
    count = 1+len(sound)//HOP
    padded = np.pad(sound**2, (WINDOW//2, WINDOW))
    total = np.r_[0., np.cumsum(padded)]
    at = np.arange(count)*HOP
    level = np.sqrt(np.maximum(0., total[at+WINDOW]-total[at])/WINDOW)
    top = np.percentile(level, 95) or 1.
    level = np.clip(level/top, 0., 1.)
    edges = np.flatnonzero(np.diff(np.r_[False, level < .06, False])).reshape(-1, 2)*HOP/RATE
    return level, [[round(float(a), 3), round(float(b), 3)] for a, b in edges if b-a > .22]


def spoken(sound, words):
    """The same words with stress 0 to 1 and the place of their loud vowel, from loudness, length and pitch of the voice."""
    import numpy as np
    from scipy.signal import butter, sosfiltfilt
    # Vowels carry the voice. Hiss and rumble would only confuse.
    voice = sosfiltfilt(butter(2, (150., 1800.), "bandpass", fs=RATE, output="sos"), sound)
    level, _ = sounding(voice)
    step, rows = HOP/RATE*1000., []
    for word in words:
        a = min(len(level)-1, int(word["startMs"]/step))
        b = max(a+1, min(len(level), int(math.ceil(word["endMs"]/step))))
        part = level[a:b]
        peak = float(part.max())
        # The stroke belongs to where the vowel starts to be loud, not to its middle.
        loud = int(np.argmax(part >= .75*peak))
        rows.append((peak, float(np.mean(np.sort(part)[-max(1, len(part)//2):])), pitch(sound, a*HOP, b*HOP), word["startMs"]+loud*step, word["endMs"]-word["startMs"]))
    peak, mean, tone, vowel, long = (np.array(v, float) for v in zip(*rows))
    letters = np.array([max(2., len(w["text"].strip(" .,;:!?"))) for w in words])
    rank = lambda v: (np.argsort(np.argsort(v, kind="stable"), kind="stable")+.5)/len(v)  # noqa: E731
    seen = tone > 0
    high = np.where(seen, rank(np.where(seen, tone, np.median(tone[seen]) if seen.any() else 0.)), .5)
    score = .45*rank(.5*peak+.5*mean)+.3*high+.25*rank(long/letters**.6)
    out = []
    for word, value, at in zip(words, score, vowel):
        out.append(dict({k: word[k] for k in ("text", "startMs", "endMs")}, stress=round(float(np.clip((value-.2)/.62, 0., 1.)), 2),
                        stressMs=round(float(np.clip(at, word["startMs"], word["endMs"])), 1)))
    return out


def pitch(sound, a, b):
    """Highest steady tone of the voice in this piece, Hz, or 0."""
    import numpy as np
    best, size = [], 1024
    for start in range(a, max(a+1, b-size), 384):
        part = sound[start:start+size]
        if len(part) < size:
            break
        part = (part-part.mean())*np.hanning(size)
        power = np.fft.irfft(np.abs(np.fft.rfft(part, 2*size))**2)[:size]
        if power[0] <= 1e-9:
            continue
        lo, hi = int(RATE/420), int(RATE/70)
        k = lo+int(power[lo:hi].argmax())
        if power[k] > .45*power[0]:
            best.append(RATE/k)
    return float(np.percentile(best, 80)) if best else 0.


def hear(sound, *, bpm=None, bar=4, words=None):
    """Everything about a sound that a motion can use."""
    import numpy as np
    loud = bands(sound)
    strength, low_tones, there = starts(loud)
    found, sure = pace(strength, bpm)
    if found and bpm is None and sure > .3:
        found = octave(starts(loud, 22)[0], found)
    level, pauses = sounding(sound)
    out = dict(schema=SCHEMA_ID, seconds=round(len(sound)/RATE, 3), confidence=round(sure, 2), pauses=pauses)
    if found and sure > .05 and len(sound)/RATE > 1.5:
        places = track(strength, found)
        if there > .3 and rival(places, low_tones) > 1.15:
            # The path went along the wrong side of the beat: down there more happens between its steps than on them.
            half = np.array((places[1:]+places[:-1])//2)
            places = np.unique([max(0, i-4)+int(strength[max(0, i-4):i+5].argmax()) for i in half])
        against = rival(places, strength)
        seconds, even = exact(places, strength)
        heavy = np.array([strength[max(0, i-3):i+4].max() for i in places])
        low = np.array([np.expm1(loud[max(0, i-1):i+6, :3]).mean() for i in places])**.5
        heavy, low = heavy/(np.percentile(heavy, 90) or 1.), low/(np.percentile(low, 90) or 1.)
        # The first beat of a bar is the place in it where most happens, above all in the bass.
        sums = [float(np.mean((.5*heavy+low)[k::bar])) for k in range(min(bar, len(places)))]
        first = int(np.argmax(sums)) if len(places) >= 2*bar else 0
        step = float(np.median(np.diff(seconds))) if len(seconds) > 1 else 60./found
        out.update(bpm=round(60./step, 2), even=even, beats=[round(max(0., float(s)), 3) for s in seconds], strength=[round(float(np.clip(h, 0., 1.)), 2) for h in heavy],
                   downbeats=[int(k)+1 for k in range(first, len(places), bar)], beatsPerBar=bar,
                   otherPace=[round(v, 2) for v in (30./step, 120./step) if SLOWEST <= v <= FASTEST])
        # Two sides of a beat that are both strong are a question, not an answer.
        out["confidence"] = round(sure*(1.-.6*float(np.clip((against-.45)/.55, 0., 1.))), 2)
        if against > .3:
            out["otherPhase"] = dict(firstBeatSeconds=round(float(seconds[0]+step/2. if seconds[0] < step/2. else seconds[0]-step/2.), 3), share=round(min(1., against), 2))
        out["beats"] = [b+.001*k if k and b <= out["beats"][k-1] else b for k, b in enumerate(out["beats"])]
    peaks = [i for i in range(3, len(strength)-3) if strength[i] == strength[i-3:i+4].max() and strength[i] > 2.2]
    top = max((strength[i] for i in peaks), default=1.)
    out["accents"] = [dict(seconds=round(i*HOP/RATE, 3), strength=round(float(strength[i]/top), 2)) for i in sorted(sorted(peaks, key=lambda i: -strength[i])[:200])]
    if words:
        out["words"] = spoken(sound, words)
    return out


def validate(args):
    last = -1.
    for i, word in enumerate(args.get("words", ())):
        ok = isinstance(word["text"], str) and all(type(word[k]) in (int, float) and math.isfinite(word[k]) for k in ("startMs", "endMs")) and 0 <= word["startMs"] < word["endMs"]
        _require(ok and word["startMs"] >= last-1., f"words[{i}] needs text, startMs and endMs, in the order in which they are said.")
        last = word["startMs"]


def listen(job, args, progress):
    """The worker: reads the file and writes listen.json."""
    from plugin import save, source
    progress("listening")
    heard = hear(load(source(args["source"], {".wav"}, 256)), bpm=args.get("bpm"), bar=args.get("beatsPerBar", 4), words=args.get("words"))
    heard["source"] = args["source"]
    save(Path(job) / "listen.json", heard)
    # The accents are many. The file has them all, the answer the strongest.
    short = dict(heard, accents=sorted(sorted(heard["accents"], key=lambda row: -row["strength"])[:24], key=lambda row: row["seconds"]))
    if len(short.get("beats", ())) > 1200:
        short.update({k: short[k][:1200] for k in ("beats", "strength")}, cut="The first 1200 beats. listen.json has all.")
    return short
