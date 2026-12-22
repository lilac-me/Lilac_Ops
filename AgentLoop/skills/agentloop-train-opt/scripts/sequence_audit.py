"""Length and input digest checks for fixed padded sequences, before device transfer."""
from dataclasses import dataclass
import hashlib
import re


def parse_length(value):
    """K denotes 1024 tokens. Reject empty, float, boolean, or expression input."""
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*[kK]?", value):
        return int(value.rstrip("kK")) * (1024 if value[-1] in "kK" else 1)
    raise ValueError("sequence length must be a positive integer or an integer followed by K")


@dataclass(frozen=True)
class PaddedSequence:
    """Contiguous equal SP slices. Keep digest_parts fixed across compared layouts."""
    length: int
    sp: int
    digest_parts: int

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (self.length, self.sp, self.digest_parts)):
            raise ValueError("expected positive sequence, SP and digest dimensions")
        if self.length % self.sp:
            raise ValueError("sequence length must be divisible by SP for equal slices")
        if self.digest_parts % self.sp or self.digest_parts > self.length:
            raise ValueError("use a common digest grid divisible by each SP size and no larger than the sequence")

    @property
    def local_length(self):
        return self.length // self.sp

    def blocks(self):
        count = self.digest_parts // self.sp
        for i in range(count):
            yield slice(i * self.local_length // count, (i + 1) * self.local_length // count)

    def hashes(self, ids, labels):
        """Audit a single padded row, with labels already shifted into canonical order."""
        if ids.device.type != "cpu" or labels.device.type != "cpu":
            raise ValueError("audit before H2D")
        expected = (1, self.local_length)
        if tuple(ids.shape) != expected or tuple(labels.shape) != expected:
            raise ValueError(f"expected IDs and labels of shape {expected}, got {ids.shape} and {labels.shape}")
        result = []
        for block in self.blocks():
            digest = hashlib.sha256()
            for tensor in (ids, labels):
                digest.update(tensor[0, block].contiguous().numpy().tobytes())
            result.append(digest.hexdigest())
        return result

    def batch_digest(self, chunks, global_batch_size):
        """Chunks ordered by logical sample then SP rank. Never count EP as data replicas."""
        parts = list(chunks)
        if len(parts) != global_batch_size * self.sp or any(
                len(p) != self.digest_parts // self.sp for p in parts):
            raise ValueError("missing or extra sample, SP slice or digest block")
        return hashlib.sha256("".join(h for p in parts for h in p).encode()).hexdigest()
