"""Sober check: the normal Qwen3-8B answers the 10 locked questions. No drugs.

Safety on the shared GPU: refuses to start unless the GPU is empty, and exits (code 3) within
about a second if any other process appears on it. That is quick, but it is not a guarantee: a job
that needs all the memory in that second could still fail. So also check that no one is about to start.
Only on a driver/library mismatch at startup, use /proc and CUDA instead of nvidia-smi. Allow 600 MiB
before loading. Leave on another holder or two readings of over 1000 MiB extra, 0.25 seconds apart.
"""
import json, os, re, subprocess, sys, threading, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["HF_HUB_OFFLINE"] = "1"
PROC, MIB = Path("/proc"), 1024 ** 2
baseline = None  # MiB before loading, only for the CUDA fallback


def smi(query):
    out = subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True, timeout=5).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def ours(pid):
    """Follow parents, counting all threads of our process and its children."""
    seen = set()
    while pid > 0 and pid not in seen:
        if pid == os.getpid(): return True
        seen.add(pid)
        try:
            info = (PROC / str(pid) / "status").read_bytes()
        except OSError:
            break
        if int(re.search(rb"^Tgid:\s+(\d+)", info, re.M)[1]) == os.getpid(): return True
        pid = int(re.search(rb"^PPid:\s+(\d+)", info, re.M)[1])
    return False


def other_pids():
    return [p for p in smi("compute-apps=pid") if not ours(int(p))]


def holders():
    devices = {"/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm"}
    busy = set()
    for proc in PROC.iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid(): continue
        try:
            for fd in (proc / "fd").iterdir():
                try: target = os.readlink(fd)
                except OSError: continue  # closed during the scan
                if target in devices:
                    if (proc / "comm").read_bytes().strip() not in (b"Xorg", b"gnome-shell") and not ours(int(proc.name)):
                        busy.add(int(proc.name))
                    break
        except OSError:
            continue  # unreadable or gone
    return busy


def used_mib():
    import torch
    free, total = torch.cuda.mem_get_info()
    return (total - free) / MIB


def require_empty_gpu():
    global baseline
    baseline = None
    try:
        for _ in range(5):
            used, busy = int(smi("gpu=memory.used")[0]), other_pids()
            if busy or used > 200:
                sys.exit(f"STOP: GPU is not empty ({used} MiB used, pids {busy}). Nothing was loaded.")
            time.sleep(1)
        return
    except subprocess.CalledProcessError as e:
        if "Driver/library version mismatch" not in f"{e.stdout} {e.stderr}": raise
    for _ in range(5):
        used, busy = used_mib(), holders()
        if busy or used > 600:
            sys.exit(f"STOP: GPU is not empty ({used} MiB used, pids {busy}). Nothing was loaded.")
        time.sleep(1)
    baseline = used


def yield_to_others():
    high = False
    while True:
        try:
            if baseline is None:
                busy = other_pids()
            elif holders():
                busy = True
            else:
                import torch
                others = used_mib() - torch.cuda.memory_reserved() / MIB - baseline
                busy, high = high and others > 1000, others > 1000
        except Exception:  # if we cannot see the GPU, do not keep holding it
            busy = True
        if busy:
            os._exit(3)  # first leave, no printing: a stuck log must not delay this
        time.sleep(0.25)


def load_questions(path, locked=True):
    rows = re.findall(r"^\| (\d+) \| (.+?) \|(?: (.+?) \|)?", Path(path).read_text(), re.M)
    qs = [{"id": int(i), "question": q, "answer": a or None} for i, q, a in rows]
    if not locked:  # another set, with open questions only
        assert qs and [q["id"] for q in qs] == list(range(1, len(qs) + 1)) and all(q["answer"] is None for q in qs)
        return qs
    assert [q["id"] for q in qs] == list(range(1, 11)), "question table changed"
    assert all((q["answer"] is not None) == (q["id"] <= 6) for q in qs)
    return qs


def save(out, value):
    """Write to a temporary file, then swap, so a sudden stop cannot destroy earlier answers."""
    tmp = Path(str(out) + ".tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)


def main(questions, out, only=None):
    qs = [q for q in load_questions(questions) if only is None or q["id"] == int(only)]
    assert qs, "no such question"
    require_empty_gpu()
    threading.Thread(target=yield_to_others, daemon=True).start()

    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(0)
    name, t0 = "Qwen/Qwen3-8B", time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, attn_implementation="eager", device_map={"": 0}).eval()
    load_s, t1 = time.time() - t0, time.time()
    from huggingface_hub import try_to_load_from_cache
    revision = Path(try_to_load_from_cache(name, "config.json")).parent.name  # cache folder = commit
    for q in qs:
        enc = tok.apply_chat_template([{"role": "user", "content": q["question"]}],
                                      add_generation_prompt=True, enable_thinking=False,
                                      return_tensors="pt", return_dict=True).to(0)
        n = enc["input_ids"].shape[1]  # input_ids: [1, n]
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=100, do_sample=False,
                                 temperature=None, top_p=None, top_k=None)[0, n:]  # [new tokens]
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        q.update(output=tok.decode(ids, skip_special_tokens=True), prompt_tokens=n,
                 new_tokens=len(ids), finished=int(ids[-1]) in eos)
        save(out, {"partial": True, "answers": qs})  # never lose a run
        print(f"question {q['id']} done", flush=True)
    result = {"model": name, "revision": revision, "dtype": "bf16", "attention": "eager",
              "decoding": "greedy", "max_new_tokens": 100, "thinking": False, "drug": None,
              "torch": torch.__version__, "transformers": transformers.__version__,
              "gpu": torch.cuda.get_device_name(0), "load_seconds": round(load_s, 1),
              "generate_seconds": round(time.time() - t1, 1),
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1), "answers": qs}
    save(out, result)
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])  # questions.md, output.json, optional question number
