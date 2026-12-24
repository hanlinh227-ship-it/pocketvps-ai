"""Research-only edge budget estimator. Integer bytes; no device access or activation."""
import json
import unittest

MIB = 1 << 20
GIB = 1 << 30


def uint(name, value, positive=False):
    if type(value) is not int or value < int(positive):
        raise ValueError(name)
    return value


def budget(available, reserve, fixed, transient, block, requested_cache, inflight):
    """All terms are caller-supplied bytes; include KV, PLE, runtime in fixed.
    transient is the worst simultaneous scratch/codec buffer, excluding inflight.
    Reserve is for other services and uncertainty. Unknown terms are rejected.
    """
    for n, v in locals().copy().items():
        uint(n, v, n == 'block')
    # inflight is bytes, not a count; allocate before cache.
    base = reserve + fixed + transient + inflight
    headroom = available - base
    cache = min(requested_cache, max(0, headroom)) // block * block
    return dict(fits=base <= available, cache_bytes=cache,
                accounted_bytes=base + cache, remaining_bytes=available-base-cache,
                runtime_authorized=False)


def network_bound(mbps, target_steps, misses, encoded_bytes, framing_bytes, activation_bytes):
    """Optimistic payload bandwidth bound, not measured latency or model speed.
    Activation bytes include both directions. Caller counts all request/response
    framing and retries in framing_bytes; omit neither direction in real use.
    """
    for n, v in locals().copy().items():
        uint(n, v, n in ('mbps', 'target_steps'))
    per_step = misses * encoded_bytes + framing_bytes + activation_bytes
    # Decimal Mbps; exact integer comparison, rounded-down budget.
    bits = mbps * 1000000
    return dict(bytes_per_step=per_step, byte_budget_per_step=bits//(8*target_steps),
                meets_payload_bound=per_step*8*target_steps <= bits,
                network_only_steps_per_s=None if not per_step else bits/(8*per_step),
                runtime_authorized=False)


class Tests(unittest.TestCase):
    def test_cache_respects_reserve(self):
        r=budget(4*GIB,2*GIB,1*GIB,256*MIB,64*MIB,1*GIB,128*MIB)
        self.assertTrue(r['fits']); self.assertEqual(r['cache_bytes'],640*MIB)
        self.assertLessEqual(r['accounted_bytes'],4*GIB)
    def test_over_budget(self):
        r=budget(100,80,30,0,16,64,0)
        self.assertFalse(r['fits']); self.assertEqual(r['cache_bytes'],0)
        self.assertEqual(r['remaining_bytes'],-10)
    def test_alignment(self):
        self.assertEqual(budget(100,10,10,10,16,69,0)['cache_bytes'],64)
    def test_zero_cache(self):
        self.assertEqual(budget(100,10,10,10,16,0,0)['cache_bytes'],0)
    def test_exact_fit(self):
        r=budget(100,10,10,10,10,70,0)
        self.assertTrue(r['fits']); self.assertEqual(r['remaining_bytes'],0)
    def test_unknown_or_bool(self):
        for v in (None,True,-1,1.0):
            with self.assertRaises(ValueError): budget(v,0,0,0,1,0,0)
    def test_zero_block(self):
        with self.assertRaises(ValueError): budget(100,0,0,0,0,0,0)
    def test_inflight_not_free(self):
        self.assertEqual(budget(100,20,20,20,10,100,30)['cache_bytes'],10)
    def test_network_100mbps(self):
        r=network_bound(100,100,0,0,1000,124000)
        self.assertEqual(r['byte_budget_per_step'],125000); self.assertTrue(r['meets_payload_bound'])
    def test_network_one_byte_over(self):
        self.assertFalse(network_bound(100,100,0,0,1000,124001)['meets_payload_bound'])
    def test_streaming_bound(self):
        self.assertEqual(network_bound(100,100,1,10000000,0,0)['network_only_steps_per_s'],1.25)
    def test_overhead_counts(self):
        self.assertEqual(network_bound(100,1,2,1000,100,200)['bytes_per_step'],2300)
    def test_zero_transfer(self):
        self.assertIsNone(network_bound(100,100,0,0,0,0)['network_only_steps_per_s'])
    def test_zero_bandwidth_or_target(self):
        for b,t in ((0,1),(1,0)):
            with self.assertRaises(ValueError): network_bound(b,t,0,0,0,0)
    def test_never_authorizes(self):
        self.assertFalse(budget(100,0,0,0,1,0,0)['runtime_authorized'])
        self.assertFalse(network_bound(100,1,0,0,0,0)['runtime_authorized'])


def examples():
    # Hypothetical test values only; not live device memory or measured bandwidth.
    memory = [dict(profile=n, **budget(available,2*GIB,1*GIB,256*MIB,64*MIB,2*GIB,128*MIB))
              for n,available in [('3GiB',3*GIB),('4GiB',4*GIB),('5GiB',5*GIB)]]
    network = [dict(mbps=bw, target_steps=t, **network_bound(bw,t,1,2*MIB,1024,32768))
               for bw in (10,100,1000) for t in (10,100)]
    return dict(scope='hypothetical budgets; not a device benchmark or runtime admission',memory=memory,network=network)


if __name__ == '__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if result.wasSuccessful(): print(json.dumps(examples(),indent=2,sort_keys=True))
    raise SystemExit(0 if result.wasSuccessful() else 1)
