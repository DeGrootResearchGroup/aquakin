import asyncio, json, sys, time
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from pathlib import Path
import os
B=Path(__file__).parent
W=B/"work"; W.mkdir(exist_ok=True)
def run(fn):
    async def go():
        p=StdioServerParameters(command=sys.executable,args=["-m","aquakin","mcp","--allow-python"],env=dict(os.environ),cwd=str(B))
        async with Client(stdio_client(p)) as c:
            async def call(tool,_n=1500,_q=False,**a):
                t0=time.time()
                r=await c.call_tool(tool,a)
                if r.structured_content is not None: v=r.structured_content; v=v.get("result",v) if isinstance(v,dict) and set(v)=={"result"} else v
                else:
                    v=r.content[0].text if r.content else None
                    try: v=json.loads(v)
                    except Exception: pass
                if not _q: print(f"--- {tool} {json.dumps(a)[:300]} {'ERROR' if r.is_error else ''} {time.time()-t0:.1f}s\n",(v if isinstance(v,str) else json.dumps(v))[:_n],flush=True)
                return v
            async def wait(path):
                while True:
                    s=await call("study_status",_q=True,path=path)
                    if not isinstance(s,dict) or not s.get("running"): print("STATUS",json.dumps(s)[:900]); return s
                    await asyncio.sleep(1)
            await fn(call,wait)
    asyncio.run(go())
