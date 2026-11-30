"""Check TinyLM off the calculator, in one call:

    python check.py          # PC check + SuperH benchmark in the emulator
    python check.py host     # only the PC part

1. src/model_data.[ch] from the checkpoint (convert.py), if missing;
2. the PC build (host/tlm_host.c): integer engine vs the float reference, teacher-forced,
   a sample story, and build-bench/expected.txt (the benchmark's tokens);
3. the bare-metal SuperH benchmark (bench/) with sh-elf-gcc (or in the fxSDK Docker image),
   run in the Go emulator of hexbinoct/casio-cg50 by emu_go/tinylm_bench_probe_test.go:
   instructions per token, tokens identical to the PC's.
     CG50_EMU      the casio-cg50 checkout (default: ../casio-cg50 or ../cg50, next to this one)
     FXSDK_IMAGE   the Docker image with the fxSDK, used without sh-elf-gcc (default fxsdk:latest)
The add-in itself is built with fxsdk (CMakeLists.txt, see README.md).
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
OUT = os.path.join(HERE, "build-bench")
PROMPT = "Once upon a time"
N = 256


def run(cmd, **kw):
    print("$", " ".join(cmd))
    return subprocess.run(cmd, check=True, **kw)


def find_sh_gcc():
    for p in (shutil.which("sh-elf-gcc"), os.path.expanduser("~/.local/bin/sh-elf-gcc")):
        if p and os.path.exists(p):
            return p
    return None


def find_emulator():
    if os.environ.get("CG50_EMU"):
        cands = [os.environ["CG50_EMU"]]
    else:
        cands = [os.path.join(os.path.dirname(HERE), name) for name in ("casio-cg50", "cg50")]
    for c in cands:
        if os.path.exists(os.path.join(c, "emu_go", "tinylm_bench_probe_test.go")):
            return c
    return None


def main():
    if not os.path.exists(os.path.join(SRC, "model_data.c")):
        run([sys.executable, os.path.join(HERE, "convert.py")])
    os.makedirs(OUT, exist_ok=True)
    exe = os.path.join(OUT, "tlm_host" + (".exe" if os.name == "nt" else ""))
    run(["gcc", "-O2", "-Wall", "-Wextra", "-o", exe, os.path.join(HERE, "host", "tlm_host.c"),
         os.path.join(SRC, "tinylm.c"), os.path.join(SRC, "model_data.c"), "-lm"])
    model = os.path.join(HERE, "model", "stories260K.bin")
    if os.path.exists(model):
        run([exe, "check", model, str(N)])
    print("--- integer engine, temperature 0.8, seed 42:")
    run([exe, "gen", str(N), "205", "42", PROMPT])
    toks = subprocess.run([exe, "tokens", str(N), PROMPT], check=True, capture_output=True, text=True).stdout
    open(os.path.join(OUT, "expected.txt"), "w").write(toks)
    if sys.argv[1:] == ["host"]:
        return

    # paths relative to this folder, so the same command also runs in the fxSDK Docker image
    args = ["-m4-nofpu", "-mb", "-O2", "-ffreestanding", "-nostdlib", "-Wall", "-I", "src",
            "-I", "bench/include", "-T", "bench/link.ld", "-o", "build-bench/bench.elf",
            "bench/crt0.S", "bench/bench.c", "src/tinylm.c", "src/model_data.c", "-lgcc",
            "-Wl,--no-warn-rwx-segments"]
    gcc = find_sh_gcc()
    if gcc:
        run([gcc] + args, cwd=HERE)
    elif shutil.which("docker"):
        image = os.environ.get("FXSDK_IMAGE", "fxsdk:latest")
        run(["docker", "run", "--rm", "-v", HERE + ":/work", "-w", "/work", image, "sh-elf-gcc"] + args)
    else:
        sys.exit("neither sh-elf-gcc nor docker found: the SuperH benchmark needs the fxSDK toolchain")

    emu = find_emulator()
    if not emu:
        sys.exit("built build-bench/bench.elf, but the emulator (hexbinoct/casio-cg50) is not next to "
                 "this checkout: set CG50_EMU to its folder to run the benchmark")
    env = dict(os.environ, TINYLM_ELF=os.path.join(OUT, "bench.elf"))
    run(["go", "-C", os.path.join(emu, "emu_go"), "test", "-tags", "probe", "-run", "TestTinyLMBench",
         "-count=1", "-v", "."], env=env)


if __name__ == "__main__":
    main()
