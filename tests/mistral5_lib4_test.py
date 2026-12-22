"""CPU test of the server's choice of the Mistral 5 library by the number of cards (core/args.py resolve_model_args,
model_profile.py lib / lib2 / lib4): four devices take build_mistral5_4 (NG=4), two build_mistral5_2, three build_mistral5; the
default devices follow CUDA_VISIBLE_DEVICES. No GPU, no model, no tokenizer: a directory that is recognised as Mistral 5 and
either the built libraries (then the chosen path) or their absence (then the exit names the build to run). About a second.

    python3 tests/mistral5_lib4_test.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))

import app  # noqa: E402
import model_profile as mp  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, ".."))
LIBS = {3: "build_mistral5/libqmistral5.so", 2: "build_mistral5_2/libqmistral5.so", 4: "build_mistral5_4/libqmistral5.so"}
bad = 0


def check(name, ok, info=""):
    global bad
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"  [{info}]"))
    if not ok:
        bad += 1


def m5_dir(tmp):
    d = os.path.join(tmp, "m5")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "params.json"), "w") as f:
        json.dump({"gdp": {}, "dim": 3072, "n_layers": 41}, f)
    with open(os.path.join(d, "tekken.json"), "w") as f:
        json.dump({"model": "tekken", "vocab": []}, f)
    return d


def main():
    tmp = tempfile.mkdtemp(prefix="qe_m5l_")
    d = m5_dir(tmp)
    prof = mp.Profile(d)
    check("the directory is Mistral 5", prof.family == "mistral5", prof.family)
    for n in (2, 4):
        check(f"profile names lib{'2' if n == 2 else '4'}: {LIBS[n]}", prof.defaults.get("lib2" if n == 2 else "lib4") == LIBS[n])
    saved = {k: os.environ.get(k) for k in ("QE_LIB", "QE_DEVICES", "QE_RUNSH_DEVICES", "CUDA_VISIBLE_DEVICES")}
    try:
        for k in saved:
            os.environ.pop(k, None)
        built = {n: os.path.exists(os.path.join(ROOT, p)) for n, p in LIBS.items()}
        print("libraries built:", ", ".join(f"{n} cards: {'yes' if b else 'no'}" for n, b in built.items()) or "none")
        for n in (4, 2, 3):
            dev = ",".join(str(i) for i in range(n))
            os.environ["CUDA_VISIBLE_DEVICES"] = dev
            try:
                a = app.parse_args(["--model", d, "--devices", dev])
                want = os.path.normpath(os.path.join(ROOT, LIBS[n]))   # the server joins ROOT with "server/..": the same path, normalised
                check(f"{n} cards, --devices {dev}: {LIBS[n]}", built[n] and os.path.normpath(a.engine_lib) == want, (a.engine_lib, a.devices))
                a = app.parse_args(["--model", d])            # no --devices: the visible cards
                check(f"{n} cards, no --devices: devices '{dev}', {LIBS[n]}", a.devices == dev and os.path.normpath(a.engine_lib) == want, (a.engine_lib, a.devices))
            except SystemExit as x:
                msg = str(x)
                ng = "NG=4 " if n == 4 else "NG=2 " if n == 2 else ""
                check(f"{n} cards without the library: exit names 'NG={n} src/models/mistral5/build.sh'",
                      not built[n] and LIBS[n] in msg and f"run {ng}src/models/mistral5/build.sh" in msg, msg)
        # the profile's other two libraries are never taken for four cards, nor lib4 for three
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
        try:
            a = app.parse_args(["--model", d, "--devices", "0,1,2,3"])
            check("4 devices never take build_mistral5 or _2", not a.engine_lib.endswith((LIBS[3], LIBS[2])), a.engine_lib)
        except SystemExit:
            pass
        try:
            a = app.parse_args(["--model", d, "--devices", "0,1,2"])
            check("3 devices take build_mistral5, not _4", built[3] and a.engine_lib.endswith(LIBS[3]), a.engine_lib)
            a = app.parse_args(["--model", d, "--devices", "0,1"])
            check("2 devices take build_mistral5_2, not _4", built[2] and a.engine_lib.endswith(LIBS[2]), a.engine_lib)
        except SystemExit:
            pass
        # a --devices with blanks counts its cards
        try:
            a = app.parse_args(["--model", d, "--devices", " 0, 1 ,2,3 "])
            check("blanks in --devices: four cards", built[4] and a.engine_lib.endswith(LIBS[4]), a.engine_lib)
        except SystemExit:
            pass
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("PASSED" if not bad else f"FAILED ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
