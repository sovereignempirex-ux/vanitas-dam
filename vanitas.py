"""Vanitas local text CLI. Imports the inference engine only on demand."""
import argparse, ctypes, json, os, sys, time
from pathlib import Path
from weights import verify, download

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
FILE = MODELS / "Qwen3-0.6B-Q8_0.gguf"
URL = "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/" + FILE.name
SHA = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
SYSTEM = """You are Vanitas DAM by Vanitas, derived from Qwen3. Match the user's language, including English and Japanese.
لو المستخدم بيتكلم مصري، رد بالمصري. افهم هدفه من السياق واسأل لو فيه معلومة ضرورية ناقصة.
State uncertainty. Never invent sources, actions or test results. For code give runnable examples and edge cases."""
THREADS = max(1,min(4,(os.cpu_count() or 2)//2))
CTX = 2048

def free():
    if os.name == "nt":
        a = (ctypes.c_ulonglong*8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(a):
            raise OSError("RAM query failed")
        return a[2]/2**30
    import psutil
    return psutil.virtual_memory().available/2**30

def guard(minimum):
    if free() < minimum:
        raise RuntimeError(f"Need {minimum} GiB available RAM. Close other apps first.")

def check(path):
    verify(path, {"bytes":path.stat().st_size, "sha256":SHA})
    return path

def setup():
    MODELS.mkdir(exist_ok=True)
    if not FILE.exists():
        from urllib.request import urlopen
        part = FILE.with_suffix(".gguf.download")
        with urlopen("https://huggingface.co/api/models/Qwen/Qwen3-0.6B-GGUF?blobs=true", timeout=30) as res:
            item = next(i for i in json.load(res)["siblings"] if i["rfilename"]==FILE.name)
        if item["lfs"]["sha256"] != SHA or not 600000000 < item["size"] < 700000000:
            raise ValueError("Upstream revision changed")
        download(URL,part,item["size"])
        check(part).rename(FILE)
    print(check(FILE), FILE.stat().st_size, SHA)

def prompt(history, question, system, count):
    if "<|" in question:
        raise ValueError("Reserved chat delimiter")
    turns = list(history)
    while True:
        messages = ([("system",system)] if system else []) + [m for pair in turns for m in pair] + [("user",question)]
        out = "".join(f"<|im_start|>{r}\n{s}<|im_end|>\n" for r,s in messages)
        out += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if count(out) <= CTX-200:
            return out
        if not turns:
            raise ValueError("Input exceeds context budget")
        turns.pop(0)

def call(data):
    if not isinstance(data,dict) or data.get("name")!="add" or set(data)!={"name","a","b"}:
        raise ValueError("Unsupported function")
    if any(type(data[k]) is not int or abs(data[k])>10**9 for k in ("a","b")):
        raise ValueError("Invalid arguments")
    return data["a"]+data["b"]

def generate(llm,q,history,system,mode,show):
    from llama_cpp import LlamaGrammar
    options = {}
    if mode=="tool":
        system += ' Return only {"name":"add","a":integer,"b":integer} for the requested sum.'
        options["grammar"]=LlamaGrammar.from_string(r'root ::= "{\"name\":\"add\",\"a\":" "-"? [0-9]+ ",\"b\":" "-"? [0-9]+ "}"',verbose=False)
    elif mode=="json":
        system += " Return one JSON object."
        options["grammar"]=LlamaGrammar.from_json_schema('{"type":"object","additionalProperties":true}',verbose=False)
    enc=lambda s:llm.tokenize(s.encode(),add_bos=False,special=True)
    tokens=enc(prompt(history,q,system,lambda s:len(enc(s))))
    t=time.perf_counter()
    first=None
    answer=""
    for event in llm.create_completion(tokens,stream=True,max_tokens=192,temperature=0,stop=["<|im_end|>","<|endoftext|>"],**options):
        chunk=event["choices"][0]["text"]
        if chunk:
            first=first or time.perf_counter()
            answer+=chunk
            if show and mode=="text":
                print(chunk,end="",flush=True)
    end=time.perf_counter()
    if first is None:
        raise ValueError("Empty model output")
    if mode=="tool":
        answer=json.dumps({"call":json.loads(answer),"result":call(json.loads(answer))})
    elif mode=="json":
        if not isinstance(json.loads(answer),dict):
            raise ValueError("Expected object")
    if show:
        print("" if mode=="text" else answer)
    return answer,dict(first_text_s=first-t,elapsed_s=end-t,output_tokens_per_s=len(enc(answer))/(end-t) if mode!="tool" else None)

def benchmark(llm):
    import psutil
    proc=psutil.Process()
    cases=[("ar","ما عاصمة مصر؟","القاهرة"),("eg","معايا عشرين جنيه صرفت سبعة، فاضلي كام؟ جاوب برقم إنجليزي","13"),
           ("math","17 * 23 = ?", "391"),("code","Write Python function square(x) using **.","**"),
           ("fix","Fix Python: if x = 3: pass","=="),("instruction","Output only OK","OK"),
           ("context","Remember key Z814. "+"blue green "*650+"What was the key?","Z814"),
           ("tool","Add 19 and 8","27"),("ja","日本の首都は？","東京")]
    path=MODELS/"benchmark.jsonl"
    with path.open("w",encoding="utf8") as f:
        for variant,sysmsg in [("base",""),("dam",SYSTEM)]:
            for label,q,key in cases:
                guard(1.5)
                llm.reset()
                proc.cpu_percent()
                ans,stats=generate(llm,q,[],sysmsg,"tool" if label=="tool" else "text",False)
                ok=json.loads(ans)["result"]==27 if label=="tool" else (ans.strip()==key if label=="instruction" else key in ans)
                row=dict(variant=variant,case=label,response=ans,match=ok,cpu_pct=proc.cpu_percent(),
                         rss_bytes=proc.memory_info().rss,gpu_pct=None,**stats)
                print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
    print(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices="setup status config chat run train export benchmark".split())
    p.add_argument("question",nargs="?")
    p.add_argument("--mode",choices=["text","json","tool"],default="text")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--converter",type=Path)
    args=p.parse_args()
    cmd=args.command
    if cmd in ("status","config"):
        print(json.dumps(dict(id="vanitas-dam",organization="Vanitas",version="1.0.0 Experimental",
            threads=THREADS,context=CTX,free_GiB=round(free(),2),file=FILE.name,present=FILE.exists(),sha256=SHA)))
        return
    if cmd=="setup":
        return setup()
    if cmd in ("train","export"):
        from adapt import fit
        return fit(args)
    if cmd=="run" and not args.question:
        p.error("run needs a prompt")
    if not FILE.exists():
        raise FileNotFoundError("Run python vanitas.py setup first")
    guard(3)
    from llama_cpp import Llama
    with Llama(model_path=str(check(FILE)),n_ctx=CTX,n_batch=64,n_threads=THREADS,n_threads_batch=THREADS,
               n_gpu_layers=0,use_mmap=True,verbose=False) as llm:
        if cmd=="benchmark":
            return benchmark(llm)
        history=[]
        while True:
            q=args.question if cmd=="run" else input("> ")
            if q=="/exit":
                break
            guard(1.5)
            system=SYSTEM
            from adapt import ROUTER, predict
            if ROUTER.exists() and args.mode=="text":
                kind=predict(json.loads(ROUTER.read_text(encoding="utf8")),q)
                system+={"math":" Check the arithmetic and units.","code":" Include a minimal test when relevant.","chat":""}[kind]
            ans,_=generate(llm,q,history,system,args.mode,True)
            if cmd=="run":
                break
            history=(history+[(("user",q),("assistant",ans))])[-12:]

if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt,EOFError):
        pass
    except Exception as e:
        sys.exit(f"Vanitas DAM: {e}")
