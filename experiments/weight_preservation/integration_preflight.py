"""Read-only scheduler source audit and pinned 47-test integration preflight."""
import ast
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / 'linh-workspace/atom/rg-only-v14'
PINS = {
    'weight_probe.py': '7839f7287193d014a8f093c01c1ee988cd6c0082b41b3fb54e46aa5766d0a333',
    'exact_block.py': '5222a98c181ab62b496f692cc75fe1d7ef8cf9d6f801f19d5c3f273922793277',
    'progressive_probe.py': 'b74b866ff64dbc0db4688465c92bc562163dbc6589513996896a6e1b5ee221bb',
    'reasoning_eval.py': '731c872b9e13c1eb7a0230eba1182c90b8111583ee3408a385868f3bfb69c7cc',
}
GUARDS = {
    'cycle.py': 'e0fd90c4770590141bc651c67c405493160c102d9eeccf1ab1e6a911b26057d7',
    'timer.py': 'de02ec523227e60f8aecf8ee394f15fb6656032c40e5fed765ef99ca81c51892',
}
SUITES = tuple(n[:-3] + '.Tests' for n in PINS)
SERVICES = {'rg-atom-router', 'rg-bybit-desk', 'rg-local-vps', 'rg-atom-full-q6', 'rg-atom-train-local'}
SAFE_STRINGS = SERVICES | {'hold', 'service', 'release', 'run', 'down', 'running', 'ok', 'lock', 'battery', 'ram', 'disk', 'thermal', 'stage', 'reason'}
SENSITIVE = re.compile(r'password|secret|credential|token|cookie|api_?key|auth', re.I)


def bounded(path, cap):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        s = os.fstat(stream.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size > cap:
            raise ValueError('not a bounded regular file')
        data = stream.read(cap + 1)
    if len(data) > cap:
        raise ValueError('read limit')
    return data


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tags(node):
    return sorted({v.value for v in ast.walk(node) if isinstance(v, ast.Constant) and isinstance(v.value, str) and v.value in SAFE_STRINGS})


class Redact(ast.NodeTransformer):
    def visit_Constant(self, node):
        if isinstance(node.value, str) and node.value not in SAFE_STRINGS:
            return ast.copy_location(ast.Constant(value='<redacted>'), node)
        if isinstance(node.value, bytes):
            return ast.copy_location(ast.Constant(value=b'<redacted>'), node)
        return node
    def visit_Name(self, node):
        if SENSITIVE.search(node.id):
            node.id = '_redacted'
        return node
    def visit_Attribute(self, node):
        self.generic_visit(node)
        if SENSITIVE.search(node.attr):
            node.attr = '_redacted'
        return node


def expression(node):
    # Parse a copy; redact all string literals except guard vocabulary.
    clone = ast.parse(ast.unparse(node), mode='eval').body
    return ast.unparse(Redact().visit(clone))[:600]


def inspect_guard(data):
    tree = ast.parse(data)
    parents = {id(c): p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    def scope(node):
        while id(node) in parents:
            node = parents[id(node)]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return '_redacted' if SENSITIVE.search(node.name) else node.name
        return '<module>'
    rows = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and tags(node):
            value = node.value
            if value is not None:
                rows.append(dict(line=node.lineno, scope=scope(node), kind='assignment_value', tags=tags(node), expr=expression(value)))
        elif isinstance(node, (ast.If, ast.While, ast.IfExp)):
            t = tags(node.test)
            body = tags(node)
            if t or 'hold' in body or 'rg-bybit-desk' in body:
                rows.append(dict(line=node.lineno, scope=scope(node), kind='condition', tags=body, expr=expression(node.test)))
        elif isinstance(node, ast.Return) and node.value is not None and tags(node):
            rows.append(dict(line=node.lineno, scope=scope(node), kind='return_value', tags=tags(node), expr=expression(node.value)))
    return sorted(rows, key=lambda x:x['line'])[:24]


def mem_kib():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def main():
    if len(sys.argv) != 1:
        raise SystemExit('no arguments')
    report = dict(run_id='RG29-INTEGRATION-PREFLIGHT', scope='read-only audit and synthetic tests; no model execution', machine=platform.machine(), python=platform.python_version(), hashes={}, guards={}, tests_run=0, tests_passed=False, runtime_authorized=False, model_modified=False)
    try:
        for name, pin in PINS.items():
            actual = sha(bounded(HERE / name, 16384))
            report['hashes'][name] = actual
            if actual != pin:
                raise ValueError('dependency hash mismatch: ' + name)
        ram = mem_kib()
        report['available_ram_kib'] = ram
        if ram is None or ram < 2 * 1024**2:
            raise ValueError('RAM reserve unavailable')
        if shutil.disk_usage(HERE).free < 64 * 1024**2:
            raise ValueError('disk reserve unavailable')
        # Never import or execute the actual scheduler. Review its AST only.
        if ROOT.is_dir() and ROOT.resolve() == ROOT:
            for name, pin in GUARDS.items():
                try:
                    data = bounded(ROOT / name, 65536)
                    actual = sha(data)
                    report['guards'][name] = dict(sha256=actual, matches_previous=actual == pin, redacted_ast=inspect_guard(data))
                except (OSError, ValueError, SyntaxError) as exc:
                    report['guards'][name] = dict(unavailable=type(exc).__name__)
        else:
            report['guards']['status'] = 'project directory unavailable; host test only'
        env = os.environ.copy()
        for key in ('PYTHONPATH','PYTHONHOME','PYTHONSTARTUP'):
            env.pop(key, None)
        r = subprocess.run([sys.executable,'-B','-s','-m','unittest','-q',*SUITES],cwd=HERE,env=env,capture_output=True,text=True,timeout=35,check=False)
        log = r.stdout + r.stderr
        m = re.search(r'Ran (\d+) tests? in ',log)
        report['tests_run'] = int(m[1]) if m else 0
        report['test_exit_code'] = r.returncode
        report['tests_passed'] = r.returncode == 0 and report['tests_run'] == 47 and re.search(r'^OK\s*$',log,re.M) is not None
        report['test_summary'] = [x for x in log.splitlines() if x.startswith('Ran ') or x == 'OK']
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        report['blocker'] = type(exc).__name__
    report['available_ram_kib_after'] = mem_kib()
    report['limits'] = ['AST is redacted static evidence, not executed guard behavior.', 'Real model, SoC, reference, complete inventory and HOLD still need independent clearance.', 'No runtime or service mutation.']
    print(json.dumps(report,sort_keys=True,separators=(',',':')))
    return 0 if report['tests_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
