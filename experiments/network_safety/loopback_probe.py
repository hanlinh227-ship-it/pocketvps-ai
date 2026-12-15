"""NET-06 isolated TCP loopback safety prototype. No external hosts or model files."""
import hashlib
import hmac
import json
import secrets
import socket
import struct
import time
import unittest

MAGIC = b'AN06'
HEADER = struct.Struct('!4s16sQI')
TAG = 32
MAX_PAYLOAD = 65536
MAX_WIRE = 1048576
TIMEOUT = 0.2


class Rejected(ValueError):
    pass


def frame(key, session, seq, payload):
    if len(session) != 16 or not 0 <= seq < 2**64 or len(payload) > MAX_PAYLOAD:
        raise Rejected('frame bounds')
    raw = HEADER.pack(MAGIC, session, seq, len(payload)) + payload
    return raw + hmac.digest(key, raw, 'sha256')


def read_exact(sock, size, deadline):
    buf = bytearray()
    while len(buf) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise Rejected('deadline')
        sock.settimeout(remaining)
        try:
            part = sock.recv(size - len(buf))
        except (OSError, TimeoutError) as e:
            raise Rejected('transport') from e
        if not part:
            raise Rejected('disconnect')
        buf.extend(part)
    return bytes(buf)


class Receiver:
    """One session, one direction. Any failure permanently closes that session."""
    def __init__(self, key, session, cap=MAX_WIRE):
        if not 0 < cap <= MAX_WIRE:
            raise Rejected('cap')
        self.key, self.session, self.cap = key, session, cap
        self.seq = 0
        self.charged = 0
        self.closed = False

    def receive(self, sock):
        if self.closed:
            raise Rejected('closed')
        deadline = time.monotonic() + TIMEOUT
        try:
            if self.charged + HEADER.size + TAG > self.cap:
                raise Rejected('wire cap')
            # Reserve header before receiving; reserve full declared frame before body.
            self.charged += HEADER.size
            header = read_exact(sock, HEADER.size, deadline)
            magic, session, seq, n = HEADER.unpack(header)
            if magic != MAGIC or session != self.session or seq != self.seq or n > MAX_PAYLOAD:
                raise Rejected('header or replay')
            if self.charged + n + TAG > self.cap:
                raise Rejected('wire cap')
            self.charged += n + TAG
            body = read_exact(sock, n + TAG, deadline)
            payload, mac = body[:n], body[n:]
            if not hmac.compare_digest(mac, hmac.digest(self.key, header + payload, 'sha256')):
                raise Rejected('authentication')
            self.seq += 1
            return payload
        except (Rejected, OSError) as e:
            self.closed = True
            sock.close()
            raise Rejected(str(e)) from e


def admit(*, ram_mib, disk_mib, soc_c, services_ok, paid, release_ok):
    """Illustrative production gate; not the real Atom guard or permission to run."""
    return (type(paid) is bool and not paid and services_ok is True and release_ok is True
            and ram_mib >= 2048 and disk_mib >= 1024 and soc_c is not None and 0 <= soc_c < 65)


class LoopbackTests(unittest.TestCase):
    def setUp(self):
        self.key, self.session = secrets.token_bytes(32), secrets.token_bytes(16)
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(self.listener.close)
        self.listener.settimeout(TIMEOUT)
        self.listener.bind(('127.0.0.1', 0))
        self.listener.listen(1)
        self.client = socket.create_connection(self.listener.getsockname(), TIMEOUT)
        self.addCleanup(self.client.close)
        self.server, addr = self.listener.accept()
        self.addCleanup(self.server.close)
        self.listener.close()
        self.assertEqual(addr[0], '127.0.0.1')
        self.receiver = Receiver(self.key, self.session)

    def send(self, seq=0, payload=b'weight-block', key=None, session=None):
        self.client.sendall(frame(self.key if key is None else key, self.session if session is None else session, seq, payload))

    def rejects(self, receiver=None):
        r = self.receiver if receiver is None else receiver
        with self.assertRaises(Rejected): r.receive(self.server)
        self.assertTrue(r.closed)

    def test_roundtrip(self):
        payload = bytes(range(256))*16
        self.send(payload=payload)
        self.assertEqual(hashlib.sha256(self.receiver.receive(self.server)).digest(), hashlib.sha256(payload).digest())
        self.send(seq=1, payload=b'next')
        self.assertEqual(self.receiver.receive(self.server), b'next')

    def test_wrong_key(self):
        self.send(key=secrets.token_bytes(32)); self.rejects()

    def test_wrong_session(self):
        self.send(session=secrets.token_bytes(16)); self.rejects()

    def test_replay(self):
        self.send(); self.receiver.receive(self.server); self.send(); self.rejects()

    def test_out_of_order(self):
        self.send(seq=1); self.rejects()

    def test_corruption(self):
        b = bytearray(frame(self.key,self.session,0,b'block')); b[HEADER.size] ^= 1
        self.client.sendall(b); self.rejects()

    def test_declared_oversize(self):
        self.client.sendall(HEADER.pack(MAGIC,self.session,0,MAX_PAYLOAD+1)); self.rejects()

    def test_budget(self):
        r = Receiver(self.key,self.session,HEADER.size+TAG+5)
        self.send(payload=b'123456'); self.rejects(r)
        self.assertLessEqual(r.charged,r.cap)

    def test_cumulative_budget(self):
        r = Receiver(self.key,self.session,HEADER.size+TAG+5)
        self.send(payload=b'12345'); self.assertEqual(r.receive(self.server),b'12345')
        self.rejects(r)

    def test_disconnect(self):
        self.client.sendall(b'AN'); self.client.shutdown(socket.SHUT_WR); self.rejects()

    def test_deadline(self):
        self.client.sendall(b'AN'); self.rejects()

    def test_fail_closed(self):
        self.send(seq=1); self.rejects(); self.rejects()


class GuardTests(unittest.TestCase):
    def test_missing_soc_or_hold(self):
        x = dict(ram_mib=4096,disk_mib=2048,soc_c=None,services_ok=True,paid=False,release_ok=True)
        self.assertFalse(admit(**x)); x['soc_c']=40; x['release_ok']=False
        self.assertFalse(admit(**x)); x['release_ok']=True; self.assertTrue(admit(**x))

    def test_paid_hot_or_low_ram(self):
        x=dict(ram_mib=4096,disk_mib=2048,soc_c=40,services_ok=True,paid=True,release_ok=True)
        self.assertFalse(admit(**x)); x['paid']=False; x['soc_c']=70; self.assertFalse(admit(**x))
        x['soc_c']=40; x['ram_mib']=1024; self.assertFalse(admit(**x))


if __name__ == '__main__':
    suite=unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps({'scope':'actual local TCP loopback; no LAN or Qwen4','tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'pass':result.wasSuccessful(),'source_sha256':hashlib.sha256(open(__file__,'rb').read()).hexdigest()}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
