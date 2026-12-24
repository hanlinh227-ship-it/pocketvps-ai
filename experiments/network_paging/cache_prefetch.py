"""NET-03: causal paging policies on synthetic traces; no sockets or model weights."""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
import unittest
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

BLOCK = 8 * 1024**2
WIRE = 2 * 1024**2 + 64  # assumed encoded payload + request metadata
STEPS = 256
POLICIES = ('naive', 'lru', 'eager', 'guarded')
PROFILES = ('hot', 'phase', 'uniform')
SEEDS = (43, 44, 45)


def trace(profile, seed):
    rng = random.Random(seed)
    result = []
    for t in range(STEPS):
        chosen = []
        while len(chosen) < 4:
            if profile == 'hot':
                b = rng.randrange(12 if rng.random() < .7 else 96)
            elif profile == 'phase':
                b = (4 * (t % 8) + 32 * ((t // 64) % 3) + len(chosen)) % 96 if rng.random() < .9 else rng.randrange(96)
            else:
                b = rng.randrange(96)
            if b not in chosen:
                chosen.append(b)
        result.append(tuple(chosen))
    return result


def percentile(values, q):
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)] if values else None


def simulate(steps, policy, cache_mib, mbps, rtt_ms, gap_ms=250, outage=()):
    """Serial demand reads; completed speculative reads overlap only fixed idle windows."""
    if policy not in POLICIES or cache_mib < 0 or mbps <= 0 or rtt_ms < 0 or gap_ms < 0:
        raise ValueError('invalid simulation configuration')
    capacity = 0 if policy == 'naive' else cache_mib * 1024**2 // BLOCK
    service = WIRE * 8 / (mbps * 1e6) * 1000 + rtt_ms
    cache = OrderedDict()  # block -> unused speculative flag
    edges, counts = defaultdict(Counter), Counter()
    prev = None
    demand = hits = misses = prefetch = useful = wasted = peak = completed = 0
    elapsed = 0.0
    latencies = []
    aborted = False

    def store(block, speculative):
        nonlocal wasted, peak
        if not capacity:
            return
        if len(cache) == capacity:
            _, unused = cache.popitem(last=False)
            wasted += int(unused)
        cache[block] = speculative
        peak = max(peak, len(cache))

    for i, current in enumerate(steps):
        if len(current) != len(set(current)) or any(type(b) is not int or b < 0 or b >= 96 for b in current):
            raise ValueError('invalid trace')
        delay = 0.0
        down = i in outage
        for block in current:
            demand += 1
            if block in cache:
                hits += 1
                useful += int(cache[block])
                cache[block] = False
                cache.move_to_end(block)
            else:
                misses += 1
                if down:
                    aborted = True
                    break
                delay += service
                store(block, False)
        if aborted:
            elapsed += delay
            break
        # Train only on transitions observed through the CURRENT step.
        if prev is not None:
            for b in prev:
                edges[b].update(current)
                counts[b] += 1
        prev = current
        if policy in ('eager', 'guarded') and capacity and not down:
            total = sum(counts[b] for b in current)
            scores = Counter()
            for b in current:
                scores.update(edges[b])
            candidates = sorted(scores, key=lambda b: (-scores[b], b))
            window = gap_ms
            for b in candidates:
                if window + 1e-9 < service:
                    break
                if b in cache or b in current:
                    continue
                if policy == 'guarded':
                    p = scores[b] / total if total else 0
                    if total < 12 or p < .6:
                        continue
                    if len(cache) == capacity:
                        victim = next(iter(cache))
                        victim_p = scores[victim] / total if total else 0
                        if victim in current or (not cache[victim] and victim_p > .15):
                            continue
                store(b, True)
                prefetch += 1
                window -= service
        completed += 1
        latencies.append(delay + gap_ms)
        elapsed += delay + gap_ms
    unused = sum(cache.values())
    # A failed demand during outage sends no modeled payload. All completed fetches count.
    transfers = misses - int(aborted) + prefetch
    wire = transfers * WIRE
    assert hits + misses == demand and useful + wasted + unused == prefetch
    assert peak <= capacity and completed <= len(steps)
    return dict(completed_steps=completed, aborted=int(aborted), demand_reads=demand, hits=hits,
                misses=misses, prefetch_reads=prefetch, prefetch_used=useful, prefetch_wasted=wasted + unused,
                wire_bytes=wire, bytes_per_completed_step=wire / completed if completed else None,
                hit_rate=hits / demand if demand else None, p50_ms=percentile(latencies, .5),
                p95_ms=percentile(latencies, .95), elapsed_ms=elapsed,
                simulated_steps_per_s=completed * 1000 / elapsed if elapsed else None,
                peak_cache_mib=peak * BLOCK / 1024**2)


class Tests(unittest.TestCase):
    def test_naive(self):
        r = simulate([(0,), (0,)], 'naive', 512, 100, 10)
        self.assertEqual((r['hits'], r['misses'], r['wire_bytes']), (0, 2, 2 * WIRE))
    def test_lru_hit(self):
        r = simulate([(0,), (0,)], 'lru', 8, 100, 10)
        self.assertEqual((r['hits'], r['wire_bytes']), (1, WIRE))
    def test_lru_eviction(self):
        self.assertEqual(simulate([(0,), (1,), (0,)], 'lru', 8, 100, 10)['misses'], 3)
    def test_zero_cache(self):
        self.assertEqual(simulate([(0,), (0,)], 'guarded', 0, 100, 10)['prefetch_reads'], 0)
    def test_slow_link(self):
        r = simulate(trace('phase', 43), 'eager', 128, 10, 10)
        self.assertEqual(r['prefetch_reads'], 0)
    def test_outage_abort(self):
        r = simulate([(0,), (1,), (0,)], 'lru', 8, 100, 10, outage=(1,))
        self.assertEqual((r['completed_steps'], r['aborted'], r['wire_bytes']), (1, 1, WIRE))
    def test_outage_cached(self):
        r = simulate([(0,), (0,)], 'lru', 8, 100, 10, outage=(1,))
        self.assertEqual((r['completed_steps'], r['aborted']), (2, 0))
    def test_invalid_trace(self):
        with self.assertRaises(ValueError): simulate([(0, 0)], 'lru', 8, 100, 10)
    def test_invalid_config(self):
        with self.assertRaises(ValueError): simulate([(0,)], 'lru', 8, 0, 10)
    def test_causal_prefix(self):
        prefix = trace('phase', 43)[:60]
        a = simulate(prefix, 'guarded', 128, 1000, 10)
        # Changing the suffix cannot affect accounting up to an injected first-miss outage.
        b = simulate(prefix + [(95,)], 'guarded', 128, 1000, 10, outage=(60,))
        if b['aborted']:
            self.assertEqual(a['wire_bytes'], b['wire_bytes'])
        self.assertEqual(a, simulate(prefix, 'guarded', 128, 1000, 10))
    def test_accounting_all_policies(self):
        for p in POLICIES:
            r = simulate(trace('phase', 43), p, 128, 1000, 10)
            self.assertEqual(r['wire_bytes'], (r['misses'] + r['prefetch_reads']) * WIRE)
            self.assertEqual(r['prefetch_used'] + r['prefetch_wasted'], r['prefetch_reads'])
            self.assertLessEqual(r['peak_cache_mib'], 128)
    def test_deterministic_trace(self):
        self.assertEqual(trace('hot', 43), trace('hot', 43))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('.'))
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    test_count = suite.countTestCases()
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    rows = []
    traces = {(p, s): trace(p, s) for p in PROFILES for s in SEEDS}
    for (profile, seed), steps in traces.items():
        digest = hashlib.sha256(json.dumps(steps, separators=(',', ':')).encode()).hexdigest()
        for cache in (128, 512):
            for bw in (10, 100, 1000):
                for rtt in (1, 10, 50):
                    for p in POLICIES:
                        rows.append(dict(profile=profile, seed=seed, trace_sha256=digest, policy=p,
                                         cache_mib=cache, mbps=bw, rtt_ms=rtt,
                                         **simulate(steps, p, cache, bw, rtt)))
    assert len(rows) == 648
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = dict(run_id='NET03-SYNTH-20261215-001', python=sys.version.split()[0], scenarios=len(rows),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    results_sha256=hashlib.sha256((args.output / 'results.csv').read_bytes()).hexdigest(),
                    block_bytes=BLOCK, assumed_wire_bytes=WIRE, steps=STEPS, gap_ms=250,
                    tests=test_count,
                    limits='synthetic trace, assumed transport and compute windows, no actual model, network, energy or RSS')
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))
    for profile in PROFILES:
        for p in POLICIES:
            r = [x for x in rows if x['profile']==profile and x['policy']==p and x['cache_mib']==128 and x['mbps']==1000 and x['rtt_ms']==10]
            avg = lambda k: sum(x[k] for x in r) / len(r)
            print(profile,p,round(avg('bytes_per_completed_step')/1e6,3),round(avg('p95_ms'),2),round(avg('hit_rate')*100,2),round(avg('prefetch_reads'),1),round(avg('prefetch_wasted'),1),round(avg('simulated_steps_per_s'),3))


if __name__ == '__main__':
    main()
