"""CPU: read the included first-layer trace. Optional: --capture synthetic BF16 inputs."""
from pathlib import Path
import json
import sys


def inspect(record):
    print(record["source"])
    for label in ("together","halves"):
        events = record[label]
        print(label, "start_us duration_us event correlation stream grid blocks registers/thread")
        for event in events:
            grid=event.get("grid")
            blocks=grid[0]*grid[1]*grid[2] if grid else "-"
            print(event["t"],event["dur"],event["name"],
                  event.get("correlation") if event.get("correlation") is not None else "-",
                  event.get("stream","-"),grid or "-",blocks,event.get("registers","-"))
    print("changed",record["changed"],"of",record["size"],"max_abs",record["max_abs"])


def capture(q,k,v,source):
    # q:[8,15,1,64], k/v:[8,5,2177,64]. All keys already visible.
    import torch, tempfile
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from torch.profiler import profile, ProfilerActivity
    result = {"source":source,"torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(),
              "shapes":[list(x.shape) for x in (q,k,v)]}

    def collect(label,step):
        def run():
            return [sdpa(q[i:i+step],k[i:i+step],v[i:i+step],enable_gqa=True)
                    for i in range(0,8,step)]
        run()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            parts=run()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"trace.json"
            p.export_chrome_trace(str(f))
            events=json.loads(f.read_text())['traceEvents']
        rows=[]
        for event in events:
            name=event["name"]
            cat=event.get("cat")
            args=event.get("args",{})
            if cat=="kernel":
                name=name.split("<")[0].split("::")[-1]
                attr={"grid":args["grid"],"block":args["block"],"stream":args["stream"],
                      "registers":args.get("registers per thread")}
            elif cat=="cuda_runtime" and ("LaunchKernel" in name or name=="cudaDeviceSynchronize"):
                attr={}
            elif name=="aten::scaled_dot_product_attention":
                attr={}
            else:
                continue
            rows.append(dict(t=event['ts'],dur=event['dur'],name=name,
                             correlation=args.get('correlation'),**attr))
        if not any('grid' in e for e in rows):
            raise RuntimeError("No device events. Check CUPTI or use the supplied trace.")
        rows.sort(key=lambda e:e['t'])
        first=rows[0]["t"]
        for row in rows:
            row['t']=round(row['t']-first,3)
        result[label]=rows
        return torch.cat(parts)

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        a,b=collect("together",8),collect("halves",4)
    diff=(a.float()-b.float()).abs()
    result.update(size=a.numel(),changed=int((diff!=0).sum()),max_abs=diff.max().item())
    return result


if __name__=="__main__":
    if "--capture" in sys.argv:
        import torch
        torch.manual_seed(412)
        q=torch.randn(8,15,1,64,dtype=torch.bfloat16,device="cuda")
        k,v=torch.randn(2,8,5,2177,64,dtype=q.dtype,device="cuda").unbind()
        print(json.dumps(capture(q,k,v,"synthetic"),indent=1))
    else:
        path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("results")/"first.json"
        inspect(json.loads(path.read_text()))
