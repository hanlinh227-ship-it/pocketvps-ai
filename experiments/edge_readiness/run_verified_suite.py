"""Bounded Atom synthetic suite. Does not load a model or authorize runtime."""
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = {
    'block_integrity.py': '20741694b0b51862bb6235cf776398e3561329c7dd9e49df782791c625930c6b',
    'edge_probe.py': '8964e0338faf33c03cb8e575f2360865c091a720b7b03c3951266f6e622c297c',
    'integration_probe.py': 'b82b2c275704c31f08b6fba6ea276541f5fb5889c0eeaa25318f1109ed951802',
    'loopback_probe.py': 'f3de1d6c72590e70a51806ebc1a68b900425d24e7c70dd5a347618d2637f9411',
    'resource_budget.py': '2c20ca137f655389b0484b1d9aa1af6f05c2f88193573fea4226eb5eb448c40d',
    'tls_probe.py': '41867585a4731f2e78b2162bb379fb62617c2a5027599f3e4527b7585a9b1d1d',
}
SUITES = ('block_integrity.Tests', 'loopback_probe.LoopbackTests',
          'loopback_probe.GuardTests', 'integration_probe.IntegrationTests',
          'tls_probe.TLSTests', 'edge_probe.Tests', 'resource_budget.Tests')
EXPECTED = 85


def available_kib():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def main():
    report = dict(run_id='RG22-VERIFIED-SUITE', scope='synthetic local tests only',
                  python=platform.python_version(), machine=platform.machine(),
                  runtime_authorized=False, expected_tests=EXPECTED,
                  status='blocked', passed=False, tests_run=None, hashes={})
    try:
        if len(sys.argv) != 1:
            raise ValueError('no arguments accepted')
        for name, expected in PINS.items():
            path = ROOT / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 16384:
                raise ValueError('missing or invalid source: ' + name)
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            report['hashes'][name] = actual
            if actual != expected:
                raise ValueError('hash mismatch: ' + name)
        before = available_kib()
        report['available_ram_kib_before'] = before
        report['temp_free_bytes'] = shutil.disk_usage(tempfile.gettempdir()).free
        report['openssl_available'] = shutil.which('openssl') is not None
        if before is None or before < 2 * 1024**2:
            raise ValueError('available RAM unknown or below 2 GiB')
        if report['temp_free_bytes'] < 64 * 1024**2:
            raise ValueError('temporary storage below 64 MiB')
        if not report['openssl_available']:
            raise ValueError('existing OpenSSL executable required; no install')
        env = os.environ.copy()
        for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONSTARTUP'):
            env.pop(key, None)
        start = time.monotonic()
        result = subprocess.run([sys.executable, '-B', '-s', '-m', 'unittest', '-v', *SUITES],
                                cwd=ROOT, env=env, capture_output=True, text=True,
                                timeout=45, check=False)
        report['elapsed_seconds'] = round(time.monotonic() - start, 6)
        report['available_ram_kib_after'] = available_kib()
        report['exit_code'] = result.returncode
        log = result.stdout + result.stderr
        match = re.search(r'Ran (\d+) tests? in ', log)
        report['tests_run'] = int(match.group(1)) if match else None
        report['log_tail'] = log[-12000:]
        report['passed'] = (result.returncode == 0 and report['tests_run'] == EXPECTED
                            and re.search(r'^OK\s*$', log, re.M) is not None)
        report['status'] = 'pass' if report['passed'] else 'fail'
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        report['blocker'] = str(exc)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
