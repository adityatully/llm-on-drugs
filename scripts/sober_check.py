"""Sober check: the normal Qwen3-8B answers the 10 locked questions. No drugs.

Safety on the shared GPU: refuses to start unless the GPU is empty, and exits
at once if any other process appears on it, so other jobs always win.
"""
import json, os, re, subprocess, sys, threading, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["HF_HUB_OFFLINE"] = "1"


def smi(query):
    out = subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True, timeout=20).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def other_pids():
    return [p for p in smi("compute-apps=pid") if p != str(os.getpid())]


def require_empty_gpu():
    for _ in range(5):
        used = int(smi("gpu=memory.used")[0])
        if other_pids() or used > 200:
            sys.exit(f"STOP: GPU is not empty ({used} MiB used, pids {other_pids()}). Nothing was loaded.")
        time.sleep(1)


def yield_to_others():
    while True:
        try:
            busy = other_pids()
        except Exception as e:  # if we cannot see the GPU, do not keep holding it
            busy = [f"nvidia-smi failed: {e}"]
        if busy:
            print(f"STOP: another process needs the GPU ({busy}). Leaving now.", flush=True)
            os._exit(3)
        time.sleep(1)


def load_questions(path):
    rows = re.findall(r"^\| (\d+) \| (.+?) \|(?: (.+?) \|)?", Path(path).read_text(), re.M)
    qs = [{"id": int(i), "question": q, "answer": a or None} for i, q, a in rows]
    assert [q["id"] for q in qs] == list(range(1, 11)), "question table changed"
    assert all((q["answer"] is not None) == (q["id"] <= 6) for q in qs)
    return qs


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
        Path(out).write_text(json.dumps({"partial": True, "answers": qs}, ensure_ascii=False))  # never lose a run
        print(f"question {q['id']} done", flush=True)
    result = {"model": name, "revision": revision, "dtype": "bf16", "attention": "eager",
              "decoding": "greedy", "max_new_tokens": 100, "thinking": False, "drug": None,
              "torch": torch.__version__, "transformers": transformers.__version__,
              "gpu": torch.cuda.get_device_name(0), "load_seconds": round(load_s, 1),
              "generate_seconds": round(time.time() - t1, 1),
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1), "answers": qs}
    Path(out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])  # questions.md, output.json, optional question number
