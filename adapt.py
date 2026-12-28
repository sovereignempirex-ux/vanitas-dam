"""CPU-only supervised adaptation. The router experiment needs only Python."""
import json, random, re, subprocess, sys, unicodedata
from collections import Counter
from pathlib import Path
from vanitas import SYSTEM, MODELS, ROOT, guard, THREADS

BASE = MODELS/"original"
OUT = MODELS/"lora"
ROUTER = MODELS/"router.json"

def split(lines):
    groups = {}
    seen = {}
    for line in lines:
        if not line.strip():
            continue
        kind,q,a = [unicodedata.normalize("NFC",s.strip()) for s in line.split("|")]
        key=" ".join(q.casefold().split())
        if not key or not a or "<|" in line:
            raise ValueError("Invalid record")
        if key in seen:
            if seen[key]!=(kind,a):
                raise ValueError("Conflicting labels")
            continue
        seen[key]=(kind,a)
        groups.setdefault(kind,[]).append((kind,q,a))
    train,val,test=[],[],[]
    rng=random.Random(42)
    for rows in groups.values():
        if len(rows)<3:
            raise ValueError("Too few records")
        rng.shuffle(rows)
        train.extend(rows[2:])
        val.append(rows[0])
        test.append(rows[1])
    return train,val,test

def data():
    return split((ROOT/"examples.txt").read_text(encoding="utf8").splitlines())

def features(s):
    return set(re.findall(r"\w+",s.casefold()))

def predict(w,q):
    scores={k:sum(v.get(x,0) for x in features(q)) for k,v in w.items()}
    return max(scores,key=scores.get) if max(scores.values())>0 else "chat"

def router():
    train,val,test=data()
    w={k:Counter() for k in sorted({r[0] for r in train})}
    def hits(rows):
        return sum(predict(w,q)==k for k,q,_ in rows)
    before=hits(train)
    for _ in range(8):
        for k,q,_ in train:
            guess=predict(w,q)
            if guess!=k:
                w[k].update(features(q))
                w[guess].subtract(features(q))
    MODELS.mkdir(exist_ok=True)
    ROUTER.write_text(json.dumps(w,sort_keys=True),encoding="utf8")
    print(dict(before=before,train=hits(train),val=hits(val),test=hits(test),sizes=list(map(len,(train,val,test)))))

def fit(args):
    if args.question=="router" and args.command=="train":
        return router()
    if args.question=="fetch" and args.command=="train":
        from huggingface_hub import snapshot_download
        return snapshot_download("Qwen/Qwen3-0.6B",revision="167b8104f88905a951069f5f95f9776908da5f68",
            local_dir=BASE,allow_patterns=["*.json","*.safetensors","*.jinja","*.txt","LICENSE*"])
    if not (BASE/"config.json").exists():
        raise FileNotFoundError("Prepare original weights with train fetch")
    guard(7)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import LoraConfig, PeftModel, get_peft_model
    torch.set_num_threads(min(2,THREADS))
    set_seed(42)
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(BASE,local_files_only=True,use_safetensors=True,torch_dtype=torch.float32)
    if args.command=="export":
        dest=MODELS/"merged"
        merged=PeftModel.from_pretrained(base,str(OUT/"adapter"),local_files_only=True).merge_and_unload(safe_merge=True)
        merged.save_pretrained(dest,safe_serialization=True)
        tok.save_pretrained(dest)
        if args.converter:
            subprocess.run([sys.executable,str(args.converter),str(dest),"--outfile",str(MODELS/"dam-f16.gguf"),"--outtype","f16"],check=True)
        return
    model=get_peft_model(base,LoraConfig(r=4,lora_alpha=8,target_modules=["q_proj","v_proj"],
        layers_to_transform=[27],task_type="CAUSAL_LM"))
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=0.0003)
    train,val,test=data()
    OUT.mkdir(parents=True,exist_ok=True)
    ck=OUT/"state.pt"
    def loss(row):
        guard(2)
        _,q,a=row
        context=tok.apply_chat_template([dict(role="system",content=SYSTEM),dict(role="user",content=q)],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=tok.encode(context,add_special_tokens=False)
        target=tok.encode(a+"<|im_end|>",add_special_tokens=False)
        if len(ids)+len(target)>256:
            raise ValueError("Example too long")
        return model(input_ids=torch.tensor([ids+target]),labels=torch.tensor([[-100]*len(ids)+target]),use_cache=False).loss
    @torch.no_grad()
    def evaluate(rows):
        model.eval()
        return sum(loss(r).item() for r in rows)/len(rows)
    start=0
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    if args.resume:
        state=torch.load(ck,map_location="cpu",weights_only=True)
        model.load_state_dict(state["weights"],strict=False)
        opt.load_state_dict(state["optimizer"])
        start=state["step"]
        before=state["before"]
    else:
        if ck.exists():
            raise ValueError("Checkpoint exists. Use --resume")
        before=evaluate(val)
    model.train()
    for i,row in enumerate(train[start:],start+1):
        opt.zero_grad()
        value=loss(row)
        if not torch.isfinite(value):
            raise ValueError("Nonfinite loss")
        value.backward()
        opt.step()
        torch.save(dict(step=i,weights={k:v.detach() for k,v in params.items()},optimizer=opt.state_dict(),before=before),ck.with_suffix(".tmp"))
        ck.with_suffix(".tmp").replace(ck)
        print(i,value.item(),flush=True)
    model.save_pretrained(OUT/"adapter")
    metrics=dict(validation_before=before,validation_after=evaluate(val),test_after=evaluate(test))
    (OUT/"loss.json").write_text(json.dumps(metrics))
    print(metrics)
