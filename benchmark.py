import argparse, csv, itertools, json, os, platform, subprocess, time
from pathlib import Path
import psutil

def main():
    p=argparse.ArgumentParser()

    p.add_argument('--bench', required=True, help='Path to llama-bench executable')
    p.add_argument('--models', nargs='+', required=True)
    p.add_argument('--threads', nargs='+', type=int, default=[1,2,4])
    p.add_argument('--prompt', type=int, default=128)
    p.add_argument('--tokens', type=int, default=64)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--out', default='results')
    
    a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    
    if min(a.threads+[a.prompt,a.tokens,a.repeats])<1: p.error('All counts must be positive')
    
    rows=[]; raw=[]
    
    for model,threads in itertools.product(a.models,a.threads):
        cmd=[a.bench,'-m',model,'-t',str(threads),'-p',str(a.prompt),'-n',str(a.tokens),'-r',str(a.repeats),'-ngl','0','-o','json']
        
        print('Running',model,threads,flush=True)
        
        start=time.monotonic(); peak=0; cpu=[]
        
        # Files avoid pipe deadlocks while sampling the child process.
        with (out/'stdout.tmp').open('w+') as stdout,(out/'stderr.tmp').open('w+') as stderr:
            proc=subprocess.Popen(cmd,stdout=stdout,stderr=stderr)
            child=psutil.Process(proc.pid); child.cpu_percent(None)
            while proc.poll() is None:
                try:
                    peak=max(peak,child.memory_info().rss); cpu.append(child.cpu_percent(None))
                except psutil.NoSuchProcess: break
                time.sleep(.1)
            proc.wait(); stdout.seek(0); stderr.seek(0); result=stdout.read(); error=stderr.read()
        
        if proc.returncode: raise RuntimeError(error)
        
        elapsed=time.monotonic()-start
        
        records=json.loads(result); raw.extend(records)
        
        for r in records:
            rows.append(dict(model=Path(model).name,threads=threads,test='prompt' if r['n_prompt'] else 'generation',tokens=r['n_prompt'] or r['n_gen'],tokens_per_second=r['avg_ts'],stddev_tps=r.get('stddev_ts'),mean_latency_ms=r['avg_ns']/1e6,peak_run_rss_mib=round(peak/2**20,2),mean_run_cpu_percent=round(sum(cpu[1:])/max(1,len(cpu)-1),2) if len(cpu)>1 else None,run_wall_seconds=round(elapsed,3)))
        
        with (out/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        
        (out/'raw.json').write_text(json.dumps(raw,indent=2))
        (out/'metadata.json').write_text(json.dumps(dict(platform=platform.platform(),cpu=platform.processor(),logical_cores=os.cpu_count(),physical_cores=psutil.cpu_count(logical=False),ram_gib=psutil.virtual_memory().total/2**30,arguments=vars(a)),indent=2))
    
    print('Saved',out/'results.csv')

if __name__=='__main__': main()
