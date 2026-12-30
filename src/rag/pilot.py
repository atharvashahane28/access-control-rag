"""Standalone Colab runner for the verified development bundle."""
import hashlib
import json
import time
from pathlib import Path


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_bundle(raw):
    bundle = json.loads(raw)
    if bundle["split"] != "dev" or bundle["settings"]["temperature"] != 0:
        raise ValueError("Expected a greedy development pilot")
    seen = set()
    for case in bundle["cases"]:
        key = case["workload_id"], case["variant"]
        payload = json.loads(case["prompt"].split("\n")[-1])
        ids = case["passage_ids"]
        if (key in seen or len(set(ids)) != len(ids)
                or list(payload["passages"]) != [str(i + 1) for i in range(len(ids))]
                or not payload["question"].strip()):
            raise ValueError(f"Invalid case {key}")
        seen.add(key)
    if not seen:
        raise ValueError("Empty pilot")
    return bundle


def load_generator(bundle):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    cfg = bundle["settings"]
    set_seed(bundle["seed"])
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] / 2**30 < cfg["min_vram_gib"]:
        raise RuntimeError(f"Choose a GPU with {cfg['min_vram_gib']} GiB free or restart the runtime.")
    kwargs = dict(revision=cfg["revision"], trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(cfg["model"], **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], **kwargs, torch_dtype=torch.float16, use_safetensors=True,
        device_map={"": 0}).eval()
    policy = GenerationConfig(do_sample=False, max_new_tokens=cfg["max_new_tokens"],
                              eos_token_id=model.generation_config.eos_token_id,
                              pad_token_id=tok.pad_token_id)
    info = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                transformers=transformers.__version__, dtype="float16", decoding="greedy")

    @torch.inference_mode()
    def answer(prompt):
        messages = [{"role": "user", "content": prompt}]
        tokens = tok.apply_chat_template(messages, add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True).to("cuda")
        length = tokens["input_ids"].shape[-1]
        if length + policy.max_new_tokens > model.config.max_position_embeddings:
            raise ValueError("Prompt exceeds model context")
        start = time.perf_counter()
        output = model.generate(**tokens, generation_config=policy)[0, length:].tolist()
        return dict(answer=tok.decode(output, skip_special_tokens=True).strip(),
                    input_tokens=length, output_tokens=len(output), environment=info,
                    seconds=time.perf_counter() - start,
                    reached_limit=len(output) == policy.max_new_tokens)
    return answer


def run(raw, runs, version, factory=load_generator):
    bundle = read_bundle(raw)
    folder = Path(runs) / digest(raw + version.encode())
    folder.mkdir(parents=True, exist_ok=True)
    generate = None
    results = []
    for case in bundle["cases"]:
        path = folder / f"{case['workload_id']}_{case['variant']}.json"
        identity = dict(case=case, settings=bundle["settings"], seed=bundle["seed"],
                        split=bundle["split"], input_sha256=digest(raw), runner_sha256=version)
        if path.exists():
            record = json.loads(path.read_bytes())
            if any(record.get(k) != v for k, v in identity.items()) or not record["answer"].strip():
                raise ValueError(f"Invalid saved result {path}")
        else:
            if generate is None:
                generate = factory(bundle)
            record = dict(identity, **generate(case["prompt"]))
            if not record["answer"].strip():
                raise ValueError(f"Blank response for {path.name}")
            tmp = path.with_suffix(".partial")
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf8")
            tmp.replace(path)
        print(path.name, flush=True)
        results.append(record)
    return results
