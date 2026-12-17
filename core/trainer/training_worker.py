"""Subprocess entry point for YOLO training.

Spawned by core.trainer.worker.TrainingWorker as `<app> --training-worker`
(see services.app_process). Like the inference worker it has no PyQt6
import and is dispatched from the very top of main.py, so it behaves the
same whether the app runs from source or as a frozen executable -- which
is exactly what the old approach of shelling out to the `yolo` console
script could not do (that script only exists inside a Python environment
with ultralytics installed, never inside a PyInstaller bundle).

Protocol: one JSON line on stdin holding the ultralytics train() keyword
arguments (plus "model", the weights to start from) -- or, with
"evaluate": true, a request to score a trained model on the test images
(core.trainer.evaluate). Everything
ultralytics prints goes to stdout as-is for the GUI's Training Monitor to
show. Exit code 0 on success, 1 on failure, 130 when interrupted.
"""
import json
import sys
import traceback


def _configure_stdout():
    # stdout is a pipe to the GUI: line-buffer it so log lines arrive as
    # they happen, and never let a stray emoji from ultralytics raise
    # UnicodeEncodeError on a Windows code page.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass


def _make_augmented_copies(overrides, offline) -> int:
    """Make the Albumentations copies of the training split and point
    `overrides["data"]` at the data.yaml that adds them to the training
    images (validation and test unchanged). 0 when done, else an exit code."""
    from pathlib import Path

    from core.trainer import augment

    problem = augment.available()
    if problem:
        print(f"Cannot make the augmented copies: {problem}")
        return 1
    root = Path(overrides["data"]).parent
    steps = offline.get("steps") or []
    print(f"Making {offline['copies']} augmented copies of every annotated training image "
          f"(validation and test images are not copied): {augment.describe(steps)}")

    def report(text, done, total):
        # Progress redraws with '\r' (throttled by the GUI); the last one ends the line.
        print(text, end="\n" if done == total else "\r", flush=True)

    try:
        data = augment.make_copies(root, offline["copies"], steps,
                                   imgsz=int(overrides.get("imgsz") or 640), report=report)
    except KeyboardInterrupt:
        print("Training interrupted.")
        return 130
    except Exception as exc:
        print(f"Could not make the augmented copies: {exc}")
        traceback.print_exc(file=sys.stdout)
        return 1
    overrides["data"] = str(data)
    print(f"Training on the original images plus the copies: {data}")
    return 0


def _drop_unknown_settings(overrides, known) -> dict:
    """Remove the settings this ultralytics does not know (e.g. cls_pw before
    8.4): it refuses the whole run over one unknown key. Returns what was
    removed, so it can be reported."""
    dropped = {k: overrides.pop(k) for k in [k for k in overrides if k not in known]}
    if dropped:
        import ultralytics
        listed = ", ".join(f"{k}={v}" for k, v in dropped.items())
        print(f"Note: this Ultralytics ({ultralytics.__version__}) does not know these "
              f"settings, so training goes on without them: {listed}. Update Ultralytics "
              f"(the app needs 8.4 or newer) to use them.")
    return dropped


# Model families that need a newer Ultralytics than an old install may have:
# file name prefix -> (first version that knows it, its name for the user).
_NEEDS_VERSION = {"yolo26": ((8, 4), "YOLO26")}


def _too_old_for(model_path, version: str) -> str:
    """A message when this Ultralytics `version` cannot train `model_path`
    (e.g. YOLO26 before 8.4 would fail with a confusing download error),
    else ""."""
    from pathlib import Path
    name = Path(str(model_path)).name.lower()
    for prefix, (needed, family) in _NEEDS_VERSION.items():
        if not name.startswith(prefix):
            continue
        try:
            have = tuple(int(part) for part in version.split(".")[:2])
        except ValueError:
            return ""
        if have < needed:
            return (f"{family} models need Ultralytics {'.'.join(map(str, needed))} or newer, "
                    f"but this one is {version}. Choose a YOLO11 model, or update Ultralytics.")
    return ""


def _evaluate(request, model_path) -> int:
    """Score a trained model on the test images (core.trainer.evaluate)."""
    try:
        from core.trainer import evaluate
        return evaluate.run({**request, "model": model_path})
    except KeyboardInterrupt:
        print("Evaluation interrupted.")
        return 130
    except Exception as exc:
        print(f"Evaluation failed: {exc}")
        traceback.print_exc(file=sys.stdout)
        return 1


def main() -> int:
    _configure_stdout()

    line = sys.stdin.readline()
    try:
        overrides = json.loads(line)
        model_path = overrides.pop("model")
    except (json.JSONDecodeError, KeyError, AttributeError) as exc:
        print(f"Could not parse the training request: {exc}")
        return 1

    frozen = bool(getattr(sys, "frozen", False))
    print(f"SegmentME training worker (python {sys.version.split()[0]}, "
          f"{'packaged app' if frozen else 'source checkout'})")

    if overrides.pop("evaluate", False):
        return _evaluate(overrides, model_path)

    offline = overrides.pop("offline_augment", None)
    if offline and offline.get("copies"):
        code = _make_augmented_copies(overrides, offline)
        if code:
            return code

    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT

        print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
        print(f"Base model: {model_path}")
        problem = _too_old_for(model_path, ultralytics.__version__)
        if problem:
            print(f"Training failed: {problem}")
            return 1
        _drop_unknown_settings(overrides, DEFAULT_CFG_DICT)

        model = YOLO(model_path)
        model.train(**overrides)
    except KeyboardInterrupt:
        print("Training interrupted.")
        return 130
    except Exception as exc:
        print(f"Training failed: {exc}")
        traceback.print_exc(file=sys.stdout)
        return 1

    save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
    if save_dir:
        print(f"Training complete. Results saved to {save_dir}")
    else:
        print("Training complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
