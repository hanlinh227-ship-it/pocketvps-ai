"""SpiralDrive V34: bounded reversible predictor/residual reference codec.

Research only. No production registry writes, downloads, model substitution,
or inference claims. Every stored BF16/I64 bit is reconstructed exactly.
Requires Python >=3.10 and NumPy. A tile is independently addressable.
"""
import hashlib
import struct
import zlib
import numpy as np

MAGIC = b"SCF34\0\0\0"
HEADER = struct.Struct("<8sBBHII32s")
MAX_RAW = 256 * 1024
INDEX_BYTES = 16
MODES = ("raw", "zlib", "byte_shuffle", "row_xor", "prototype_xor", "bitplanes")

def _words(raw, width, cols):
    if width not in (2, 8) or not 1 <= cols <= 65535:
        raise ValueError("unsupported width/columns")
    if not 0 < len(raw) <= MAX_RAW or len(raw) % (width * cols):
        raise ValueError("tile size or alignment")
    return np.frombuffer(raw, dtype=f"<u{width}").reshape(-1, cols)

def _shuffle(raw, width):
    return np.frombuffer(raw, np.uint8).reshape(-1, width).T.copy().tobytes()

def _unshuffle(data, width):
    return np.frombuffer(data, np.uint8).reshape(width, -1).T.copy().tobytes()

def _inflate(data, expected):
    dec = zlib.decompressobj()
    out = dec.decompress(data, expected + 1)
    if len(out) != expected or not dec.eof or dec.unused_data or dec.unconsumed_tail:
        raise ValueError("invalid compressed length or trailing data")
    return out

def prototype(u):
    # Coordinate-wise bit-majority learned only on this bounded tile.
    # Cost of the predictor is explicitly included in the candidate payload.
    p = np.zeros(u.shape[1], dtype=u.dtype)
    for bit in range(u.dtype.itemsize * 8):
        votes = np.count_nonzero((u >> bit) & 1, axis=0)
        p |= (votes * 2 > len(u)).astype(u.dtype) << bit
    return p

def feedback_step(source, prediction, mask):
    """Exact bit-space residual feedback, not floating-point training.
    Every mask corrects precisely the selected source bits.
    """
    if source.shape != prediction.shape or source.dtype != prediction.dtype:
        raise ValueError("feedback shape/dtype")
    return prediction ^ ((source ^ prediction) & mask)

def encode_tile(raw, width=2, cols=128):
    raw = bytes(raw)
    u = _words(raw, width, cols)
    candidates = [(0, raw), (1, zlib.compress(raw, 3)),
                  (2, zlib.compress(_shuffle(raw, width), 3))]
    # Predict a row from the previous reconstructed row; first row is literal.
    delta = u.copy()
    delta[1:] = u[1:] ^ u[:-1]
    candidates.append((3, zlib.compress(_shuffle(delta.tobytes(), width), 3)))
    # Per-coordinate prototype, exact XOR residual. Store prototype once.
    p = prototype(u)
    residual = u ^ p
    candidates.append((4, p.tobytes() +
                       zlib.compress(_shuffle(residual.tobytes(), width), 3)))
    # Each plane can be entropy coded without widening the stored words.
    n = u.size
    if n % 8 == 0:
        flat = u.ravel()
        planes = b"".join(np.packbits(((flat >> bit) & 1).astype(np.uint8),
                                      bitorder="little").tobytes()
                          for bit in range(width * 8))
        candidates.append((5, zlib.compress(planes, 3)))
    mode, payload = min(candidates, key=lambda x: (len(x[1]), x[0]))
    blob = HEADER.pack(MAGIC, width, mode, cols, len(raw), len(payload),
                       hashlib.sha256(raw).digest()) + payload
    return blob, {MODES[m]: HEADER.size + len(v) + INDEX_BYTES
                  for m, v in candidates}

def decode_tile(blob):
    if len(blob) < HEADER.size or len(blob) > HEADER.size + MAX_RAW:
        raise ValueError("archive bounds")
    magic, width, mode, cols, nbytes, size, source_hash = HEADER.unpack_from(blob)
    if (magic != MAGIC or width not in (2, 8) or mode >= len(MODES)
            or not 1 <= cols <= 65535 or not 0 < nbytes <= MAX_RAW
            or nbytes % (width * cols) or size > nbytes
            or len(blob) != HEADER.size + size):
        raise ValueError("invalid tile metadata")
    payload = blob[HEADER.size:]
    if mode == 0:
        raw = payload
    elif mode == 1:
        raw = _inflate(payload, nbytes)
    elif mode in (2, 3, 4):
        pn = cols * width if mode == 4 else 0
        if pn >= len(payload):
            raise ValueError("invalid predictor")
        delta = _unshuffle(_inflate(payload[pn:], nbytes), width)
        if mode == 2:
            raw = delta
        else:
            u = _words(delta, width, cols).copy()
            if mode == 3:
                np.bitwise_xor.accumulate(u, axis=0, out=u)
            else:
                p = np.frombuffer(payload[:pn], dtype=u.dtype)
                np.bitwise_xor(u, p, out=u)
            raw = u.tobytes()
    else:
        n = nbytes // width
        if n % 8:
            raise ValueError("invalid plane alignment")
        planes = _inflate(payload, nbytes)
        u = np.zeros(n, dtype=f"<u{width}")
        stride = n // 8
        for bit in range(width * 8):
            bits = np.unpackbits(np.frombuffer(planes[bit*stride:(bit+1)*stride],
                                               np.uint8), bitorder="little")
            u |= bits.astype(u.dtype) << bit
        raw = u.tobytes()
    if len(raw) != nbytes or hashlib.sha256(raw).digest() != source_hash:
        raise ValueError("source bit mismatch")
    return raw

def read_word(blob, position):
    raw = decode_tile(blob)
    _, width, _, _, _, _, _ = HEADER.unpack_from(blob)
    if not 0 <= position < len(raw) // width:
        raise IndexError("word outside tile")
    return int.from_bytes(raw[position*width:(position+1)*width], "little")

def project_bf16(blob, x):
    """Reference tile projection. No full-model allocation.
    Uses original BF16 bits expanded only for this tile. Floating-point
    operator parity with an independent full model is still a separate gate.
    """
    raw = decode_tile(blob)
    _, width, _, cols, _, _, _ = HEADER.unpack_from(blob)
    if width != 2:
        raise ValueError("not BF16")
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (cols,) or not np.isfinite(x).all():
        raise ValueError("invalid input vector")
    w = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
    return w.reshape(-1, cols) @ x

def storage_bits(archive_bytes, elements, index_records):
    return 8 * (archive_bytes + INDEX_BYTES * index_records) / elements

