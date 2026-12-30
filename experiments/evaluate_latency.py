import argparse
import csv
import sys
import time
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import model_manager as mm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    with (ROOT/'data'/'benchmark_queries.csv').open(encoding='utf-8-sig', newline='') as f:
        queries = list(csv.DictReader(f))
    if not queries:
        raise ValueError('Empty benchmark')
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    summaries = []
    fields = ['model','query_id','run','seconds','new_tokens','hit_cap','total_seconds']
    with (out/'latency_runs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for route, load in [('SMALL', mm.load_small_model), ('MEDIUM', mm.load_medium_model)]:
            mm.small_model = mm.small_tokenizer = mm.medium_model = mm.medium_tokenizer = None
            mm.clear_gpu()
            mm.synchronize()
            start = time.perf_counter()
            load()
            mm.synchronize()
            cold = time.perf_counter()-start
            mm.generate_response('What is 2 + 2?', route, seed=42, max_new_tokens=200)
            records = []
            for q in queries:
                for run in range(1, args.runs+1):
                    s = mm.generate_response(q['query'], route, seed=41+run, return_stats=True, max_new_tokens=200)
                    r = dict(model=route, query_id=q['query_id'], run=run, **{k:s[k] for k in fields[3:]})
                    writer.writerow(r)
                    f.flush()
                    records.append(r)
                print(route, q['query_id'], 'done', flush=True)
            times = [r['seconds'] for r in records]
            summaries.append(f'{route}: n={len(records)}, cold load={cold:.3f}s, warm generation mean={st.mean(times):.3f}s, SD={st.stdev(times) if len(times)>1 else 0:.3f}s, median={st.median(times):.3f}s, aggregate tokens/s={sum(r["new_tokens"] for r in records)/sum(times):.3f}, cap hit={100*st.mean(r["hit_cap"] for r in records):.2f}%, warm end-to-end mean={st.mean(r["total_seconds"] for r in records):.3f}s')
    mm.small_model = mm.small_tokenizer = mm.medium_model = mm.medium_tokenizer = None
    mm.clear_gpu()
    from cara_backend import cara_route
    cara_route('What is 2 + 2?')
    overhead = []
    with (out/'router_latency.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['query_id','seconds'])
        for q in queries:
            mm.synchronize(); start = time.perf_counter()
            cara_route(q['query'])
            mm.synchronize(); elapsed = time.perf_counter()-start
            overhead.append(elapsed); w.writerow([q['query_id'], elapsed])
    summaries.append(f'Warm router mean={1000*st.mean(overhead):.3f} ms; median={1000*st.median(overhead):.3f} ms')
    summaries.append('Cold loads use local model cache if available. Warm generation excludes loading, tokenization and decoding. Router timing excludes initial history encoding and is measured with no generator loaded. Normal application model switches incur additional overhead. No direct energy or FLOP measurement.')
    text = '\n'.join(summaries)
    (out/'latency_summary.txt').write_text(text, encoding='utf-8')
    print(text)

if __name__ == '__main__':
    main()
