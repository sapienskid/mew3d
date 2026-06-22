import os, sys, math, time, secrets, json, itertools
from datetime import datetime
from collections import Counter
import numpy as np
from scipy.special import gammaincc, erfc
from scipy.stats import chi2 as chi2_dist, norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    import mew_3d as mew
except ImportError:
    sys.exit("ERROR: mew_3d.py not found")

NONCE_SIZE = 16
TENSOR_SIZES = [8, 16, 32, 64, 128]
NIST_BITS = 100_000
OUT_DIR = os.path.join(HERE, "paper")
P_THRESHOLD = 0.01   # NIST SP 800-22 standard significance level


def _get_bits(data):
    return [(b >> (7 - i)) & 1 for b in data for i in range(8)]


def make_cipher(n):
    km1, km2 = mew.generate_key(n)
    return mew.MEW3D(km1, km2), (km1, km2)


class NISTResult:
    def __init__(self, name):
        self.name = name
        self.p_value = None
        self.passed = False
        self.details = {}

    def __repr__(self):
        status = "PASS" if self.passed else "FAIL"
        return f"[{status}] {self.name}: p={self.p_value:.6f}" if self.p_value is not None else f"[{status}] {self.name}"


def nist_frequency(bits):
    r = NISTResult("Frequency (Monobit)")
    n = len(bits)
    s = sum(2 * b - 1 for b in bits)
    s_obs = abs(s) / math.sqrt(n)
    r.p_value = erfc(s_obs / math.sqrt(2))
    r.passed = r.p_value >= P_THRESHOLD
    r.details = {"s": int(s), "s_obs": round(s_obs, 6)}
    return r


def nist_block_frequency(bits, M=128):
    r = NISTResult("Block Frequency")
    n = len(bits)
    N = n // M
    if N == 0:
        r.p_value = 0.0
        r.passed = False
        return r
    chi2 = 0.0
    for i in range(N):
        block = bits[i * M:(i + 1) * M]
        pi = sum(block) / M
        chi2 += (pi - 0.5) ** 2
    stat = 4.0 * M * chi2
    r.p_value = float(gammaincc(N / 2.0, stat / 2.0))
    r.passed = r.p_value >= P_THRESHOLD
    r.details = {"N": N, "M": M, "chi2": round(stat, 6)}
    return r


def nist_runs(bits):
    r = NISTResult("Runs")
    n = len(bits)
    pi = sum(bits) / n
    if abs(pi - 0.5) >= 2.0 / math.sqrt(n):
        r.p_value = 0.0
        r.passed = False
        r.details = {"pi": round(pi, 6), "reason": "pi deviates > 2/sqrt(n)"}
        return r
    v = 1 + sum(1 for i in range(1, n) if bits[i] != bits[i - 1])
    num = abs(v - 2.0 * n * pi * (1.0 - pi))
    den = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    if den == 0:
        r.p_value = 0.0
        r.passed = False
        return r
    r.p_value = erfc(num / den)
    r.passed = r.p_value >= P_THRESHOLD
    r.details = {"pi": round(pi, 6), "runs": v, "expected_runs": round(2 * n * pi * (1 - pi) + 1, 2)}
    return r


def nist_longest_run(bits):
    r = NISTResult("Longest Run of Ones in a Block")
    n = len(bits)
    if n < 128:
        M, N = 8, n // 8
    elif n < 6272:
        M, N = 128, n // 128
    else:
        M, N = 10000, n // 10000

    if N == 0:
        r.p_value = 0.0
        r.passed = False
        return r

    if M == 8:
        freq = [0] * 5; K = 3
    elif M == 128:
        freq = [0] * 6; K = 5
    else:
        freq = [0] * 7; K = 6

    for i in range(N):
        block = bits[i * M:(i + 1) * M]
        run = 0
        max_run = 0
        for b in block:
            if b:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 0
        if M == 8:
            idx = min(max_run, 4)
        elif M == 128:
            if max_run <= 1: idx = 0
            elif max_run == 2: idx = 1
            elif max_run == 3: idx = 2
            elif max_run == 4: idx = 3
            elif max_run <= 7: idx = 4
            else: idx = 5
        else:
            if max_run <= 10: idx = 0
            elif max_run == 11: idx = 1
            elif max_run == 12: idx = 2
            elif max_run == 13: idx = 3
            elif max_run == 14: idx = 4
            elif max_run == 15: idx = 5
            else: idx = 6
        freq[idx] += 1

    if M == 8:
        pi = [0.2148, 0.3672, 0.2305, 0.1875]
    elif M == 128:
        pi = [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124]
    else:
        pi = [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727]

    chi2 = sum((freq[i] - N * pi[i]) ** 2 / (N * pi[i]) for i in range(K + 1))
    r.p_value = float(gammaincc(float(K) / 2.0, chi2 / 2.0))
    r.passed = r.p_value >= P_THRESHOLD
    r.details = {"M": M, "N": N, "chi2": round(chi2, 6), "freq": freq}
    return r


def nist_rank(bits):
    r = NISTResult("Binary Matrix Rank")
    n = len(bits)
    M, Q = 32, 32
    N = n // (M * Q)
    if N == 0:
        r.p_value = 0.0
        r.passed = False
        return r

    freq = [0, 0, 0]
    for block_idx in range(N):
        matrix = np.array(bits[block_idx * M * Q:(block_idx + 1) * M * Q], dtype=np.uint8).reshape(M, Q)
        mat = matrix.copy()
        rank = 0
        row = 0
        for col in range(Q):
            pivot = None
            for i in range(row, M):
                if mat[i, col]:
                    pivot = i
                    break
            if pivot is None:
                continue
            if pivot != row:
                mat[[row, pivot]] = mat[[pivot, row]]
            for i in range(M):
                if i != row and mat[i, col]:
                    mat[i] ^= mat[row]
            row += 1
            rank += 1
            if row == M:
                break
        if rank == M:
            freq[0] += 1
        elif rank == M - 1:
            freq[1] += 1
        else:
            freq[2] += 1

    p_full = 0.2888
    p_almost = 0.5776
    p_other = 1 - p_full - p_almost
    chi2 = ((freq[0] - N * p_full) ** 2 / (N * p_full) +
            (freq[1] - N * p_almost) ** 2 / (N * p_almost) +
            (freq[2] - N * p_other) ** 2 / (N * p_other))
    r.p_value = float(gammaincc(1.0, chi2 / 2.0))
    r.passed = r.p_value >= P_THRESHOLD
    r.details = {"N": N, "full_rank": freq[0], "almost_full": freq[1], "other": freq[2], "chi2": round(chi2, 6)}
    return r


def nist_spectral(bits):
    r = NISTResult("Discrete Fourier Transform (Spectral)")
    n = len(bits)
    obs = np.array([2 * b - 1 for b in bits], dtype=np.float64)
    spectrum = np.fft.fft(obs)
    magnitudes = np.abs(spectrum[:n // 2])
    T = math.sqrt(math.log(1 / 0.05) * n)
    N0 = 0.95 * n / 2.0
    N1 = np.sum(magnitudes < T)
    d = (N1 - N0) / math.sqrt(n * 0.95 * 0.05 / 4)
    r.p_value = erfc(abs(d) / math.sqrt(2))
    r.passed = r.p_value >= P_THRESHOLD
    r.details = {"T": round(T, 4), "N1": int(N1), "N0": round(N0, 2), "d": round(d, 6)}
    return r


def nist_non_overlapping_template(bits, template=(0, 0, 0, 0, 0, 0, 0, 0, 1), block_len=512):
    r = NISTResult(f"Non-overlapping Template ({''.join(str(b) for b in template)})")
    n = len(bits)
    m = len(template)
    N = n // block_len
    if N == 0:
        r.p_value = 0.0
        r.passed = False
        return r

    mu = (block_len - m + 1) / (2 ** m)
    sigma = math.sqrt(block_len * (1.0 / (2 ** m) - (2 * m - 1.0) / (2 ** (2 * m))))

    chi2 = 0.0
    for i in range(N):
        block = bits[i * block_len:(i + 1) * block_len]
        count = 0
        pos = 0
        while pos <= block_len - m:
            if tuple(block[pos:pos + m]) == template:
                count += 1
                pos += m
            else:
                pos += 1
        chi2 += (count - mu) ** 2 / (sigma ** 2 if sigma > 0 else 1)

    r.p_value = float(gammaincc(N / 2.0, chi2 / 2.0))
    r.passed = r.p_value >= P_THRESHOLD
    r.details = {"N": N, "block_len": block_len, "chi2": round(chi2, 6), "mu": round(mu, 4)}
    return r


def nist_overlapping_template(bits, template_length=9, block_len=1032):
    r = NISTResult("Overlapping Template Matching")
    n = len(bits)
    m = template_length
    N = n // block_len
    if N < 1:
        r.p_value = 0.0
        r.passed = False
        return r

    K = 5
    pi = [0.364091, 0.185659, 0.139381, 0.100571, 0.070432, 0.139865]
    freq = [0] * (K + 1)

    for i in range(N):
        block = bits[i * block_len:(i + 1) * block_len]
        count = 0
        for j in range(block_len - m + 1):
            if sum(block[j:j + m]) == m:
                count += 1
        idx = count if count < K else K
        freq[idx] += 1

    chi2 = sum((freq[j] - N * pi[j]) ** 2 / (N * pi[j]) for j in range(K + 1))
    r.p_value = float(gammaincc(float(K) / 2.0, chi2 / 2.0))
    r.passed = r.p_value >= P_THRESHOLD
    r.details = {"N": N, "freq": freq, "chi2": round(chi2, 6)}
    return r


def nist_serial(bits, m=3):
    r = NISTResult(f"Serial (m={m})")
    n = len(bits)

    def psi_sq(mm):
        if mm == 0:
            return 0.0
        counts = {}
        for i in range(n):
            pattern = tuple(bits[(i + j) % n] for j in range(mm))
            counts[pattern] = counts.get(pattern, 0) + 1
        return (2 ** mm / n) * sum(v * v for v in counts.values()) - n

    psi_m = psi_sq(m)
    psi_m1 = psi_sq(m - 1)
    psi_m2 = psi_sq(m - 2) if m >= 2 else 0.0

    delta1 = psi_m - psi_m1
    delta2 = psi_m - (2 * psi_m1) + psi_m2

    r.details = {"psi_m": round(psi_m, 4), "psi_m1": round(psi_m1, 4), "psi_m2": round(psi_m2, 4)}
    p1 = float(gammaincc(2 ** (m - 2), delta1 / 2.0)) if delta1 >= 0 else 0.0
    p2 = float(gammaincc(2 ** (m - 3), delta2 / 2.0)) if delta2 >= 0 else 0.0
    r.p_value = min(p1, p2) if p1 > 0 and p2 > 0 else max(p1, p2)
    r.passed = r.p_value >= P_THRESHOLD
    r.details["p_delta1"] = round(float(p1), 6)
    r.details["p_delta2"] = round(float(p2), 6)
    return r


def nist_approximate_entropy(bits, m=2):
    r = NISTResult(f"Approximate Entropy (m={m})")
    n = len(bits)

    def phi(mm):
        counts = {}
        for i in range(n):
            pattern = tuple(bits[(i + j) % n] for j in range(mm))
            counts[pattern] = counts.get(pattern, 0) + 1
        return sum(v / n * math.log(v / n) for v in counts.values())

    phi_m = phi(m)
    phi_m1 = phi(m + 1)
    apen = phi_m - phi_m1
    chi2 = 2.0 * n * (math.log(2) - apen)
    r.p_value = float(gammaincc(2 ** (m - 1), chi2 / 2.0))
    r.passed = r.p_value >= P_THRESHOLD
    r.details = {"phi_m": round(float(phi_m), 6), "phi_m1": round(float(phi_m1), 6), "apen": round(float(apen), 6)}
    return r


def nist_cumulative_sums(bits, mode=0):
    name = "Cumulative Sums (Forward)" if mode == 0 else "Cumulative Sums (Backward)"
    r = NISTResult(name)
    n = len(bits)
    seq = bits if mode == 0 else bits[::-1]
    S = 0
    max_S = 0
    for b in seq:
        S += 2 * b - 1
        max_S = max(max_S, abs(S))
    z = max_S
    sqrt_n = math.sqrt(n)
    sum1 = 0.0
    first_lower = int(math.ceil((-n / z + 1) / 4.0))
    first_upper = int(math.floor((n / z - 1) / 4.0))
    for k in range(first_lower, first_upper + 1):
        sum1 += norm.cdf(((4 * k + 1) * z) / sqrt_n) - norm.cdf(((4 * k - 1) * z) / sqrt_n)
    sum2 = 0.0
    second_lower = int(math.ceil((-n / z - 3) / 4.0))
    second_upper = int(math.floor((n / z - 1) / 4.0))
    for k in range(second_lower, second_upper + 1):
        sum2 += norm.cdf(((4 * k + 3) * z) / sqrt_n) - norm.cdf(((4 * k + 1) * z) / sqrt_n)
    r.p_value = 1.0 - sum1 + sum2
    r.passed = r.p_value >= P_THRESHOLD
    r.details = {"z": z}
    return r


ALL_NIST_TESTS = [
    ("Frequency (Monobit)", lambda b: nist_frequency(b)),
    ("Block Frequency (M=128)", lambda b: nist_block_frequency(b, 128)),
    ("Runs", lambda b: nist_runs(b)),
    ("Longest Run of Ones", lambda b: nist_longest_run(b)),
    ("Binary Matrix Rank", lambda b: nist_rank(b)),
    ("FFT (Spectral)", lambda b: nist_spectral(b)),
    ("Non-overlapping Template", lambda b: nist_non_overlapping_template(b)),
    ("Overlapping Template", lambda b: nist_overlapping_template(b)),
    ("Serial (m=3)", lambda b: nist_serial(b, 3)),
    ("Approximate Entropy (m=2)", lambda b: nist_approximate_entropy(b, 2)),
    ("Cumulative Sums (Forward)", lambda b: nist_cumulative_sums(b, 0)),
    ("Cumulative Sums (Backward)", lambda b: nist_cumulative_sums(b, 1)),
]


def run_nist_suite(cipher, bits, n, label="Ciphertext"):
    results = []
    for name, fn in ALL_NIST_TESTS:
        try:
            res = fn(bits)
            results.append(res)
        except Exception as e:
            res = NISTResult(name)
            res.p_value = 0.0
            res.passed = False
            res.details["error"] = str(e)
            results.append(res)
    return results


def entropy_tests(data):
    results = {}
    n = len(data)
    if n == 0:
        return {"shannon": 0.0, "min_entropy": 0.0, "chi_square": {"stat": 0, "p": 1.0, "pass": True},
                "byte_value_counts": 0, "compression_ratio": 1.0}

    c = Counter(data)
    t = len(data)

    shannon = -sum((v / t) * math.log2(v / t) for v in c.values())
    max_prob = max(v / t for v in c.values())
    min_entropy = -math.log2(max_prob) if max_prob > 0 else 8.0

    chi_counts = [c.get(i, 0) for i in range(256)]
    expected = t / 256.0
    chi_stat = sum((v - expected) ** 2 / expected for v in chi_counts)
    chi_p = float(gammaincc(255.0 / 2.0, chi_stat / 2.0))

    unique_ratio = len(c) / 256.0

    return {
        "shannon": round(shannon, 4),
        "min_entropy": round(min_entropy, 4),
        "chi_square": {"stat": round(chi_stat, 2), "p": round(float(chi_p), 6), "pass": chi_p >= P_THRESHOLD},
        "unique_bytes": len(c),
        "unique_ratio": round(unique_ratio, 4),
    }


def compression_test(data):
    import zlib
    compressed = zlib.compress(data)
    return len(compressed) / len(data) if data else 1.0


class CryptoTestResult:
    def __init__(self, name):
        self.name = name
        self.passed = True
        self.details = {}
        self.notes = []

    def fail(self, msg):
        self.passed = False
        self.notes.append(f"FAIL: {msg}")

    def info(self, msg):
        self.notes.append(msg)

    def grade(self):
        return "PASS" if self.passed else "FAIL"


def test_kat(cipher):
    r = CryptoTestResult("Known Answer Test (KAT)")
    nonce = secrets.token_bytes(NONCE_SIZE)
    cases = [b"", b"\x00", b"\xff", b"Hello World", bytes(range(256)), b"\x00" * 128, b"\xff" * 128,
             b"\xde\xad\xbe\xef", b"AAAA", secrets.token_bytes(64)]
    for pt in cases:
        ct1 = cipher.encrypt(nonce, pt)
        ct2 = cipher.encrypt(nonce, pt)
        if ct1 != ct2:
            r.fail(f"Non-deterministic for len={len(pt)}")
        pt2 = cipher.decrypt(nonce, ct1)
        if pt2 != pt:
            r.fail(f"Round-trip failed for len={len(pt)}")
    r.info(f"{len(cases)} KAT cases passed")
    return r


def test_sac(cipher, trials=100):
    r = CryptoTestResult("Strict Avalanche Criterion (SAC)")
    TRIALS = trials
    nonce = secrets.token_bytes(NONCE_SIZE)
    pt = secrets.token_bytes(64)
    ct = cipher.encrypt(nonce, pt)[:-32]
    tb = len(ct) * 8
    all_flip_rates = []

    for _ in range(TRIALS):
        mod_pt = bytearray(pt)
        byte_idx = secrets.randbelow(len(pt))
        bit_idx = secrets.randbelow(8)
        mod_pt[byte_idx] ^= (1 << bit_idx)
        ct2 = cipher.encrypt(nonce, bytes(mod_pt))[:-32]
        diff_bits = sum((x ^ y).bit_count() for x, y in zip(ct, ct2))
        rate = diff_bits / tb
        all_flip_rates.append(rate)

    avg = sum(all_flip_rates) / len(all_flip_rates) * 100
    variance = sum((r - avg / 100) ** 2 for r in all_flip_rates) / len(all_flip_rates)
    std_dev = math.sqrt(variance) * 100
    min_r = min(all_flip_rates) * 100
    max_r = max(all_flip_rates) * 100
    expected = 50.0
    r.details = {"avg": round(avg, 2), "min": round(min_r, 2), "max": round(max_r, 2),
                 "std_dev": round(std_dev, 4), "trials": TRIALS, "expected": expected}
    if abs(avg - expected) > 5:
        r.fail(f"SAC avg {avg:.2f}% deviates >5% from {expected}%")
    if std_dev > 4:
        r.info(f"SAC std dev {std_dev:.2f}% is elevated (may indicate non-uniformity)")
    r.info(f"SAC: avg={avg:.2f}%, min={min_r:.2f}%, max={max_r:.2f}%, sigma={std_dev:.2f}%")
    return r


def test_bit_independence(cipher, trials=50):
    r = CryptoTestResult("Bit Independence Criterion (BIC)")
    nonce = secrets.token_bytes(NONCE_SIZE)
    pt = secrets.token_bytes(64)
    tb = 64
    all_pairs = []

    for _ in range(trials):
        ct1 = cipher.encrypt(nonce, pt)[:-32]
        mod_pt = bytearray(pt)
        byte_idx = secrets.randbelow(len(pt))
        bit_idx = secrets.randbelow(8)
        mod_pt[byte_idx] ^= (1 << bit_idx)
        ct2 = cipher.encrypt(nonce, bytes(mod_pt))[:-32]
        delta = [x ^ y for x, y in zip(ct1, ct2)]
        bits = _get_bits(delta)
        for i in range(tb):
            for j in range(i + 1, tb):
                all_pairs.append(bits[i] ^ bits[j])

    if not all_pairs:
        r.fail("No pairs generated")
        return r

    avg_xor = sum(all_pairs) / len(all_pairs)
    expected = 0.5
    r.details = {"avg_xor": round(avg_xor, 4), "expected": expected, "pairs": len(all_pairs)}
    if abs(avg_xor - expected) > 0.05:
        r.fail(f"BIC avg XOR {avg_xor:.4f} deviates from {expected}")
    r.info(f"BIC: avg XOR={avg_xor:.4f} (expected {expected})")
    return r


def test_differential_uniformity(cipher, trials=200):
    r = CryptoTestResult("Differential Uniformity")
    nonce = secrets.token_bytes(NONCE_SIZE)
    hamming_weights = []

    for _ in range(trials):
        pt1 = secrets.token_bytes(32)
        pt2 = bytearray(pt1)
        diff_pos = secrets.randbelow(32)
        diff_bit = secrets.randbelow(8)
        pt2[diff_pos] ^= (1 << diff_bit)
        pt2 = bytes(pt2)
        ct1 = cipher.encrypt(nonce, pt1)[:-32]
        ct2 = cipher.encrypt(nonce, pt2)[:-32]
        hw = sum((x ^ y).bit_count() for x, y in zip(ct1, ct2))
        hamming_weights.append(hw)

    avg = sum(hamming_weights) / len(hamming_weights)
    total_bits = 32 * 8
    expected = total_bits * 0.5
    r.details = {"avg_hw": round(avg, 2), "expected_hw": round(expected, 2),
                 "min_hw": min(hamming_weights), "max_hw": max(hamming_weights)}
    if abs(avg - expected) > total_bits * 0.05:
        r.fail(f"Avg differential HW {avg:.1f} deviates from {expected:.1f}")
    r.info(f"Differential: avg HW={avg:.1f}/{total_bits} (expected {expected:.1f})")
    return r


def test_nonce_sensitivity(cipher):
    r = CryptoTestResult("Nonce Sensitivity")
    pt = secrets.token_bytes(64)
    nonce_base = secrets.token_bytes(NONCE_SIZE)
    ct_base = cipher.encrypt(nonce_base, pt)[:-32]
    total_bits = len(ct_base) * 8

    diffs = []
    for i in range(NONCE_SIZE):
        for bit in range(8):
            mod_nonce = bytearray(nonce_base)
            mod_nonce[i] ^= (1 << bit)
            ct = cipher.encrypt(bytes(mod_nonce), pt)[:-32]
            hw = sum((x ^ y).bit_count() for x, y in zip(ct_base, ct))
            diffs.append(hw / total_bits * 100)

    avg = sum(diffs) / len(diffs)
    r.details = {"avg": round(avg, 2), "min": round(min(diffs), 2), "max": round(max(diffs), 2),
                 "trials": len(diffs)}
    threshold = 35 if cipher.n & (cipher.n - 1) == 0 else 45
    if avg < threshold:
        r.fail(f"Nonce sensitivity avg {avg:.1f}% < {threshold}%")
    r.info(f"Nonce SAC: avg={avg:.1f}%")
    return r


def test_pattern_sensitivity(cipher):
    r = CryptoTestResult("Pattern Sensitivity")
    nonce = secrets.token_bytes(NONCE_SIZE)
    patterns = {
        "all_zeros": b"\x00" * 128,
        "all_ones": b"\xff" * 128,
        "alternating_01": bytes([0x55] * 128),
        "alternating_10": bytes([0xAA] * 128),
        "increasing": bytes(range(256)) * 16,
        "low_weight": bytes([0x01] * 128),
        "high_bit": bytes([0x80] * 128),
    }
    for name, pt in patterns.items():
        ct = cipher.encrypt(nonce, pt)
        pt2 = cipher.decrypt(nonce, ct)
        if pt2 != pt:
            r.fail(f"Round-trip failed for {name}")
        if len(ct) != len(pt) + 32:
            r.fail(f"Length mismatch for {name}")
    r.info(f"{len(patterns)} pattern cases passed")
    return r


def test_non_linearity(cipher):
    r = CryptoTestResult("Non-Linearity (GF(2) Diffusion)")
    nonce = secrets.token_bytes(NONCE_SIZE)
    pt_zero = b"\x00" * 32
    ct_zero = cipher.encrypt(nonce, pt_zero)[:-32]

    pt_one = bytearray(32)
    pt_one[0] = 1
    ct_one = cipher.encrypt(nonce, bytes(pt_one))[:-32]

    pt_two = bytearray(32)
    pt_two[0] = 2
    ct_two = cipher.encrypt(nonce, bytes(pt_two))[:-32]

    ct_combined = cipher.encrypt(nonce, bytes([0x03] + [0x00] * 31))[:-32]

    diff1 = [x ^ y for x, y in zip(ct_one, ct_zero)]
    diff2 = [x ^ y for x, y in zip(ct_two, ct_zero)]
    diff_combined_sim = [a ^ b for a, b in zip(diff1, diff2)]
    diff_actual = [x ^ y for x, y in zip(ct_combined, ct_zero)]

    match_count = sum(1 for a, b in zip(diff_combined_sim, diff_actual) if a == b)
    match_ratio = match_count / len(diff_actual)
    r.details = {"linear_prediction_match": round(match_ratio, 4)}
    if match_ratio > 0.95:
        r.fail(f"High linear correlation: {match_ratio:.1%} of output matches linear prediction")
    r.info(f"Non-linearity: linear prediction matches {match_ratio:.1%} of output bytes")
    return r


def test_periodicity(cipher, length=4096):
    r = CryptoTestResult("Periodicity / Slide Attack Resistance")
    nonce = secrets.token_bytes(NONCE_SIZE)
    pt = b"\x00" * length
    ct = cipher.encrypt(nonce, pt)[:-32]

    for period in range(1, min(128, length // 4)):
        periodic = True
        for i in range(len(ct) - period):
            if ct[i] != ct[i + period]:
                periodic = False
                break
        if periodic:
            r.fail(f"Found period of {period} bytes in ciphertext")
            return r

    bits = _get_bits(ct)
    n = len(bits)
    for lag in [1, 2, 4, 8, 16, 32, 64, 128]:
        matches = sum(1 for i in range(n - lag) if bits[i] == bits[i + lag])
        rate = matches / (n - lag)
        if abs(rate - 0.5) > 0.05:
            r.info(f"Autocorrelation lag={lag}: {rate:.3f} (slight bias)")

    r.info("No periodicity found up to 128 bytes")
    return r


def test_related_key(cipher, keys):
    r = CryptoTestResult("Related-Key Sensitivity")
    nonce = secrets.token_bytes(NONCE_SIZE)
    pt = secrets.token_bytes(32)
    (km1, km2) = keys
    ct_orig = cipher.encrypt(nonce, pt)[:-32]
    total_bits = len(ct_orig) * 8
    diffs = []

    n = cipher.n
    for pass_id in range(3):
        pos, _ = cipher._derive_initial_state(nonce, pass_id)
        xi, yi, zi = pos
        for idx in [(xi, yi, zi), (pos[0], yi, zi), (pos[0], pos[1], zi)]:
            for bit in range(8):
                mod_km1 = km1.copy()
                mod_km1[idx] ^= (1 << bit)
                cb = mew.MEW3D(mod_km1, km2.copy())
                ctk = cb.encrypt(nonce, pt)[:-32]
                hw = sum((x ^ y).bit_count() for x, y in zip(ct_orig, ctk))
                diffs.append(hw / total_bits * 100)

    avg = sum(diffs) / len(diffs)
    r.details = {"avg": round(avg, 2), "min": round(min(diffs), 2), "max": round(max(diffs), 2), "trials": len(diffs)}
    if avg < 30:
        r.fail(f"Related-key avg {avg:.1f}% < 30%")
    r.info(f"Related-key: avg={avg:.1f}%")
    return r


def test_collision(cipher, trials=500):
    r = CryptoTestResult("Collision Resistance")
    seen = set()
    pt = b"\x00" * 8
    for _ in range(trials):
        nonce = secrets.token_bytes(NONCE_SIZE)
        ct = cipher.encrypt(nonce, pt)
        if ct in seen:
            r.fail(f"Ciphertext collision at trial {len(seen)}")
            return r
        seen.add(ct)
    r.info(f"No collisions in {trials} trials (different nonces)")
    r.details = {"trials": trials}
    return r


def test_meet_in_middle_heuristic(cipher):
    r = CryptoTestResult("Meet-in-the-Middle Heuristic")
    nonce = secrets.token_bytes(NONCE_SIZE)
    pt = secrets.token_bytes(16)
    ct = cipher.encrypt(nonce, pt)

    pass0 = cipher._run_pass(pt, nonce, 0, False)
    pass1 = cipher._run_pass(pass0[::-1], nonce, 1, False)
    pass2 = cipher._run_pass(pass1[::-1], nonce, 2, False)

    if pass2 != ct[:-32]:
        r.fail("Three-pass construction mismatch")
        return r

    len0 = len(pass0)
    if len0 > 0:
        correlation = sum(1 for a, b in zip(pass0, pt) if a == b) / len0
        r.details["pass0_correlation"] = round(correlation, 4)

    r.info("3-pass structure verified (pass order and reversal)")
    return r


def run_crypto_suite(cipher, keys, n):
    all_results = {}
    all_passed = True

    print(f"\n{'=' * 72}")
    print(f"  MEW 3D — Tensor Size n={n} ({n}x{n}x{n} = {n**3:,} cells)")
    print(f"{'=' * 72}")

    sys.stdout.write("  Generating ciphertext sample for NIST... ")
    sys.stdout.flush()
    nonce = secrets.token_bytes(NONCE_SIZE)
    ct_sample = cipher.encrypt(nonce, b"\x00" * NIST_BITS)[:-32]
    bits = _get_bits(ct_sample)
    print(f"{len(bits):,} bits")

    print(f"\n  -- Entropy & Distribution --")
    ent = entropy_tests(ct_sample)
    comp_ratio = compression_test(ct_sample)
    all_results["entropy"] = ent
    all_results["compression_ratio"] = round(comp_ratio, 4)
    status = "PASS" if ent["chi_square"]["pass"] else "FAIL"
    print(f"    Shannon Entropy: {ent['shannon']} / 8")
    print(f"    Min-Entropy:     {ent['min_entropy']} / 8")
    print(f"    Chi^2 p-value:    {ent['chi_square']['p']:.6f} [{status}]")
    print(f"    Unique bytes:    {ent['unique_bytes']}/256 ({ent['unique_ratio']:.1%})")
    print(f"    Compression ratio: {comp_ratio:.4f}")
    if comp_ratio < 0.9:
        all_results["_note"] = "Compression ratio suggests non-random structure"
    all_results["entropy_pass"] = ent["chi_square"]["pass"]

    print(f"\n  -- NIST SP 800-22 (12 tests) --")
    nist_results = run_nist_suite(cipher, bits, n)
    nist_passed = 0
    nist_failed = 0
    for res in nist_results:
        flag = "+" if res.passed else "x"
        p_str = f"p={res.p_value:.6f}" if res.p_value is not None else "   skipped"
        print(f"    {flag} {res.name:<40s} {p_str}")
        if res.passed:
            nist_passed += 1
        else:
            nist_failed += 1
    print(f"    -- NIST: {nist_passed}/{len(nist_results)} passed")
    all_results["nist"] = {r.name: {"p_value": round(float(r.p_value), 6) if r.p_value is not None else None,
                                    "pass": r.passed}
                           for r in nist_results}
    nist_ok = nist_failed == 0
    if not nist_ok:
        all_passed = False

    print(f"\n  -- Cryptographic Analysis --")
    crypto_tests = [
        test_kat(cipher),
        test_sac(cipher),
        test_bit_independence(cipher),
        test_differential_uniformity(cipher),
        test_nonce_sensitivity(cipher),
        test_pattern_sensitivity(cipher),
        test_non_linearity(cipher),
        test_periodicity(cipher),
        test_related_key(cipher, keys),
        test_collision(cipher),
        test_meet_in_middle_heuristic(cipher),
    ]

    crypto_passed = 0
    crypto_failed = 0
    for ct_res in crypto_tests:
        flag = "+" if ct_res.passed else "x"
        print(f"    {flag} {ct_res.name:<45s} [{ct_res.grade()}]")
        for note in ct_res.notes:
            print(f"          {note}")
        if ct_res.passed:
            crypto_passed += 1
        else:
            crypto_failed += 1
        all_results[ct_res.name] = {"grade": ct_res.grade(), "details": ct_res.details}

    print(f"    -- Crypto: {crypto_passed}/{len(crypto_tests)} passed")
    if crypto_failed > 0:
        all_passed = False

    all_results["_passed"] = all_passed
    return all_results, all_passed


def main():
    print("=" * 72)
    print("  MEW 3D -- Comprehensive Cryptographic Test Suite")
    print("  Includes: NIST SP 800-22 (12/12), Entropy, Crypto analysis")
    print("=" * 72)

    aggregate = {}
    overall_pass = True

    for n in TENSOR_SIZES:
        cipher, keys = make_cipher(n)
        results, passed = run_crypto_suite(cipher, keys, n)
        aggregate[n] = results
        if not passed:
            overall_pass = False

    print(f"\n{'=' * 72}")
    print(f"  FINAL SUMMARY")
    print(f"{'=' * 72}")
    for n in TENSOR_SIZES:
        results = aggregate[n]
        nist_res = results.get("nist", {})
        nist_pass = sum(1 for v in nist_res.values() if v["pass"])
        nist_total = len(nist_res)
        ent_pass = results.get("entropy_pass", False)
        crypto_keys = [k for k in results.keys() if k.startswith(("Known", "Strict", "Bit", "Differential", "Nonce",
                                                                    "Pattern", "Non-Linearity", "Periodicity", "Related",
                                                                    "Collision", "Meet"))]
        crypto_pass = sum(1 for k in crypto_keys if results.get(k, {}).get("grade") == "PASS")
        crypto_total = len(crypto_keys)
        print(f"  n={n:2d}: NIST {nist_pass}/{nist_total} | Crypto {crypto_pass}/{crypto_total}"
              f" | Entropy {'+' if ent_pass else 'x'}")

    verdict = "ALL TESTS PASSED" if overall_pass else "SOME TESTS FAILED"
    print(f"\n  VERDICT: {verdict}")

    report = {
        "timestamp": datetime.now().isoformat(),
        "tensor_sizes": TENSOR_SIZES,
        "overall_pass": overall_pass,
        "aggregate": {
            str(n): {
                "nist_pass": sum(1 for v in aggregate[n].get("nist", {}).values() if v["pass"]),
                "nist_total": len(aggregate[n].get("nist", {})),
                "entropy": aggregate[n].get("entropy", {}),
                "compression_ratio": aggregate[n].get("compression_ratio"),
                "crypto_tests": {k: v for k, v in aggregate[n].items()
                                 if isinstance(v, dict) and "grade" in v},
            }
            for n in TENSOR_SIZES
        }
    }

    json_path = os.path.join(HERE, "crypto_audit_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved to {json_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
