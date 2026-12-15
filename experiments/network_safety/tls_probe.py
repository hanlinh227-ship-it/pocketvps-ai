"""NET-06 research: mutually authenticated TLS on localhost only.
Temporary test certificates; never install them or use them on real nodes.
Requires Python ssl and an existing OpenSSL executable. No dependency install.
"""
import hashlib
import secrets
import socket
import ssl
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from loopback_probe import Receiver, Rejected, frame, HEADER, TAG


class TLSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix='atom-tls-')
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        def run(*args):
            subprocess.run(['openssl', *args], cwd=cls.root, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=15)
        for ca in ('ca', 'other'):
            run('req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:prime256v1',
                '-nodes', '-days', '1', '-subj', '/CN='+ca, '-keyout', ca+'.key',
                '-out', ca+'.pem', '-addext', 'basicConstraints=critical,CA:TRUE',
                '-addext', 'keyUsage=critical,keyCertSign,cRLSign')
        for i, (name, ca, role) in enumerate((('server','ca','serverAuth'),
            ('client','ca','clientAuth'), ('otherclient','other','clientAuth'),
            ('wrongclient','ca','clientAuth')), 1):
            run('req','-new','-newkey','ec','-pkeyopt','ec_paramgen_curve:prime256v1',
                '-nodes','-subj','/CN='+name,'-keyout',name+'.key','-out',name+'.csr')
            ext = 'basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage='+role+'\nsubjectAltName=DNS:'+name+'\n'
            (cls.root/'ext').write_text(ext)
            run('x509','-req','-in',name+'.csr','-CA',ca+'.pem','-CAkey',ca+'.key',
                '-set_serial',str(i),'-days','1','-extfile','ext','-out',name+'.pem')

    def context(self, server, cert=None, trust='ca'):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(cafile=str(self.root/(trust+'.pem')))
        if cert:
            ctx.load_cert_chain(str(self.root/(cert+'.pem')), str(self.root/(cert+'.key')))
        return ctx

    def pin(self, cert):
        return hashlib.sha256(ssl.PEM_cert_to_DER_cert((self.root/(cert+'.pem')).read_text())).digest()

    def exchange(self, *, client='client', trust='ca', hostname='server', mutate=None, cap=1048576):
        key, session = secrets.token_bytes(32), secrets.token_bytes(16)
        payload = bytes(range(256))*16
        packet = frame(key,session,0,payload)
        if mutate == 'corrupt':
            damaged = bytearray(packet); damaged[HEADER.size] ^= 1; packet = bytes(damaged)
        server_ctx = self.context(True,'server')
        client_ctx = self.context(False,client,trust)
        accepted = []
        with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
            listener.settimeout(2)
            listener.bind(('127.0.0.1',0)); listener.listen(1)
            def serve():
                try:
                    raw, addr = listener.accept()
                    with raw:
                        raw.settimeout(2)
                        if addr[0] != '127.0.0.1': raise Rejected('not loopback')
                        with server_ctx.wrap_socket(raw, server_side=True) as conn:
                            if hashlib.sha256(conn.getpeercert(binary_form=True)).digest() != self.pin('client'):
                                raise Rejected('wrong peer pin')
                            receiver = Receiver(key,session,cap)
                            accepted.append(receiver.receive(conn))
                            if mutate == 'replay': receiver.receive(conn)
                            conn.sendall(b'OK')
                            return conn.version(),receiver.charged
                except (OSError,Rejected): return None
            future = pool.submit(serve)
            reply = b''
            try:
                with socket.create_connection(listener.getsockname(),timeout=2) as raw:
                    with client_ctx.wrap_socket(raw,server_hostname=hostname) as conn:
                        if hashlib.sha256(conn.getpeercert(binary_form=True)).digest() != self.pin('server'):
                            raise Rejected('wrong server pin')
                        conn.sendall(packet+packet if mutate=='replay' else packet)
                        reply = conn.recv(2)
            except (OSError,Rejected): pass
            server_result = future.result(timeout=5)
        return payload,accepted,reply,server_result

    def test_encrypted_exact(self):
        payload,accepted,reply,result = self.exchange()
        self.assertEqual((accepted,reply),([payload],b'OK'))
        self.assertEqual(result,('TLSv1.3',HEADER.size+TAG+len(payload)))

    def reject(self, **kwargs):
        _,accepted,reply,result = self.exchange(**kwargs)
        self.assertEqual((accepted,reply,result),([],b'',None))

    def test_wrong_server_name(self): self.reject(hostname='wrong')
    def test_untrusted_server(self): self.reject(trust='other')
    def test_missing_client_cert(self): self.reject(client=None)
    def test_untrusted_client(self): self.reject(client='otherclient')
    def test_wrong_client_pin(self): self.reject(client='wrongclient')
    def test_corrupt_app_frame(self): self.reject(mutate='corrupt')
    def test_app_budget(self): self.reject(cap=HEADER.size+TAG+100)
    def test_replay(self):
        payload,accepted,reply,result = self.exchange(mutate='replay')
        self.assertEqual((accepted,reply,result),([payload],b'',None))


if __name__ == '__main__': unittest.main(verbosity=2)
