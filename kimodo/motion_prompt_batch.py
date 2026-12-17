"""Independent clips in one bounded generation job. No process or model registry."""


def validate(args):
    """Cheap admission checks before acquiring the worker and GPU leases."""
    segments = args["segments"]
    options = args["promptBatch"]
    if not 2 <= len(segments) <= 8 or any(not s["text"].strip() for s in segments):
        raise ValueError("promptBatch requires 2–8 nonempty prompts")
    incompatible = ("transition", "pins", "constraints", "constraintFile", "replaceRange")
    if args.get("samples", 1) != 1 or any(key in args for key in incompatible):
        raise ValueError("promptBatch takes one independent sample per prompt, without edits or transitions")
    if "quality" in args:
        from motion_quality import quality_policy, requirements
        policy = quality_policy(args["quality"], len(segments), external=bool(requirements(args)))
        if policy["mode"] != "strict" or policy["maxAttempts"] != 1:
            raise ValueError("promptBatch allows only a single strict quality pass")
    seconds = options.get("maxSeconds", 900)
    if type(seconds) is not int or not 1 <= seconds <= 3600:
        raise ValueError("Invalid promptBatch soft time budget")
    return seconds


def summary(args, fps):
    from motion_revise import frame_count
    count = len(args["segments"])
    return dict(count=count, frames=[frame_count(s["seconds"], fps) for s in args["segments"]],
                modelLoads=1, reuses=count-1, maxSeconds=validate(args))


def generate(args, progress, device, model, render):
    """Use the same single-prompt path including RNG reset, with one strict group decision."""
    from motion_revise import search
    from motion_quality import requirements, selection_gates
    fps = model.fps
    report = summary(args, fps)
    checks = requirements(args)
    parameters = {k: v for k, v in args.items() if k not in checks
                  and k not in ("segments", "promptBatch", "quality", "review", "reviewCandidate")}
    prompts = []
    count = report["count"]

    def render_all(seed):
        for index, segment in enumerate(args["segments"], 1):
            progress(f"generating prompt {index}/{count}")
            one = dict(parameters, seed=seed, segments=[segment])
            draft = render(one, progress, device, model)
            # Save CPU channels and the matching technical settings only.
            draft["meta"]["texts"] = [""]
            prompts.append(draft)
        progress("validating prompt batch")
        return [draft["batch"][0] for draft in prompts]

    try:
        batch, _, quality = search(render_all, args.get("quality"), args.get("seed", 42), samples=count,
                                   requested=selection_gates(args), fps=fps)
    finally:
        # render_all can outlive this call via a traceback's function reference.
        del model
    return dict(batch=batch, prompts=prompts, promptBatch=report, quality=quality, original=None,
                meta=prompts[0]["meta"], fps=fps, device=device)


def checked_summary(args, result):
    """Bind candidate positions and frame counts to this specific submitted batch."""
    report = summary(args, result["fps"])
    if (result.get("promptBatch") != report or result["samples"] != report["count"]
            or len(result["candidates"]) != report["count"]):
        raise ValueError("Invalid prompt batch summary")
    for index, c in enumerate(result["candidates"], 1):
        if (c["candidate"] != index or c["sample"] != index or c["batch"] != 1
                or c["batchSize"] != report["count"] or c["seed"] != args.get("seed", 42)):
            raise ValueError("Prompt batch candidate order changed")
    return report


def check_candidate(folder, item, candidate):
    """A switched metadata record or fingerprint must not identify a different clip."""
    from motion_hyperlink import delivery_digest
    from plugin import read
    meta = read(folder / "meta.json")
    config = meta["generationConfig"]
    if (config.get("outputSha256") != item["sha256"] or config.get("promptIndex") != item["candidate"]
            or config.get("segmentFrames") != [item["frames"]] or meta.get("num_samples") != 1
            or meta.get("texts") != [""] or meta.get("sha256") != item["sha256"]
            or meta.get("candidate") != item["candidate"] or meta["generationFingerprint"] != delivery_digest(config)
            or meta["generationFingerprint"] != candidate["generationFingerprint"]):
        raise ValueError("Prompt batch metadata differs from the submitted candidate")
