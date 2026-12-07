"""Validate the realign Viterbi model against captured runtime lattices.

Model (derived from traces/cutoff-0039fp.jsonl + cutoff-0146fp.jsonl):
  - rows: phone_act rows at 3-frame subsample; R = floor((padded-6)/3)+1
    where padded = fbank_frames + 20 trailing silence frames.
  - per phone unit: [A row][C x k rows][D row]  (k>=0)  => k+2 rows,
    or skip via B arc (0 rows, cost P).
  - tid costs: A/D = P = 0.7625680 each, C = Q = 0.2*ln2 each.
  - per word (and once more at the end): R_COST = 0.6933588.
  - emission per row: 0.5 * -(pa[row,pdf] - lnPrior[pdf]),
    lnPrior[pdf] = ln(count[pdf]/total).
  - optional sil phone at utterance start/end and between words.
"""
import json
import math
import re
import struct
import sys
import wave

LN2 = math.log(2)
LN158 = math.log(158)
P = 0.7625680
Q = 0.2 * LN2
R_COST = 0.6933588

ASSET = "models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData"


def load_phone_model():
    text = open(f"{ASSET}/AM-Conformer/am-fusion/final.mdl").read()
    trip = [tuple(map(int, l.split())) for l in
            re.search(r"<Triples>(.*?)</Triples>", text, re.S)
            .group(1).strip().splitlines()[1:] if l.strip()]
    phone_pdf = {}
    for ph, st, pdf in trip:
        phone_pdf[ph] = pdf
    phones = {}
    for line in open(f"{ASSET}/AM-Conformer/am-fusion/phones.txt"):
        parts = line.split()
        if len(parts) == 2:
            phones[parts[0]] = int(parts[1])
    counts = [float(x) for x in
              open(f"{ASSET}/AM-Conformer/am-fusion/ali_train_pdf.counts")
              .read().strip("[] \n").split()]
    return phone_pdf, phones, counts


def load_lexicon():
    data = open(f"{ASSET}/graph/production/lexicon.map", "rb").read()
    count = struct.unpack_from("<I", data, 12)[0]
    payload = data[16 + count * 4 + 8:]
    entries = {}
    for i in range(count):
        o = struct.unpack_from("<I", data, 16 + i * 4)[0]
        e = payload.index(b"\0", o)
        w = payload[o:e].decode("utf-8", errors="replace")
        p = e + 1
        n = struct.unpack_from("<I", payload, p)[0]
        p += 4
        prons = []
        for _ in range(n):
            e2 = payload.index(b"\0", p)
            prons.append(payload[p:e2].decode("utf-8").split())
            p = e2 + 1
        entries[w] = prons
    return entries


def load_symbols():
    data = open(f"{ASSET}/qnnlm/words.symmap", "rb").read()
    count = struct.unpack_from("<I", data, 12)[0]
    offs = [struct.unpack_from("<I", data, 16 + i * 4)[0]
            for i in range(count)]
    ss = 16 + count * 4

    def sym(i):
        if i >= count:
            return "?"
        s = ss + offs[i]
        e = data.index(b"\0", s)
        return data[s:e].decode("utf-8", errors="replace")
    return sym


def phone_rows(pa, wav):
    w = wave.open(wav)
    n = w.getnframes()
    fbank = (n - 400) // 160 + 1
    padded = fbank + 20
    total_rows = (padded - 6) // 3 + 1
    rows = [list(r) for r in pa]
    while len(rows) < total_rows:
        row = [-26.0] * len(pa[0])
        row[157] = 0.0
        rows.append(row)
    return rows[:total_rows], total_rows


def suffixes(n):
    if n == 1:
        return ["S"]
    return ["B"] + ["I"] * (n - 2) + ["E"]


def word_units(word, lexicon, phones):
    """Return list of alternative phone-name sequences for a word."""
    prons = lexicon.get(word)
    if not prons:
        return [[]]
    return prons


def _unit_w1(m):
    """Transition cost of a phone/sil unit spanning m rows (m >= 1):
    the runtime's HMM allows the squeezed one-row unit (captured on 0164:
    cost 2P-Q) in addition to the standard 2P+(m-2)Q runs."""
    return 2 * P + (m - 2) * Q


def _align_phones(rows, pdfs, r0, ln_prior):
    """All (rows_consumed, w1, w2) options for aligning one pronunciation's
    phones starting at row r0.  Each phone takes m>=1 rows (no skip)."""
    n_rows = len(rows)
    INF = float("inf")
    n = len(pdfs)
    # dp[u] = {rows_used: (w1, w2)}
    dp = [dict() for _ in range(n + 1)]
    dp[0][0] = (0.0, 0.0)
    for u in range(n):
        pdf = pdfs[u]
        prev = dp[u]
        if not prev:
            break
        for r, (w1, w2) in prev.items():
            if r >= n_rows - r0:
                continue
            emis = -0.5 * (rows[r0 + r][pdf] - ln_prior[pdf])
            for m in range(1, n_rows - r0 - r + 1):
                if m > 1:
                    emis += -0.5 * (rows[r0 + r + m - 1][pdf]
                                    - ln_prior[pdf])
                key = r + m
                cw1 = w1 + _unit_w1(m)
                cw2 = w2 + emis
                old = dp[u + 1].get(key)
                if old is None or cw1 + cw2 < old[0] + old[1]:
                    dp[u + 1][key] = (cw1, cw2)
    return dp[n]


def _sil_options(rows, sil_pdf, r0, ln_prior):
    """All (end_row, w1, w2) options for an optional sil at r0:
    absent (0 rows, cost 0) or m>=1 rows."""
    out = [(r0, 0.0, 0.0)]
    n_rows = len(rows)
    emis = 0.0
    for m in range(1, n_rows - r0 + 1):
        emis += -0.5 * (rows[r0 + m - 1][sil_pdf] - ln_prior[sil_pdf])
        out.append((r0 + m, _unit_w1(m), emis))
    return out


def viterbi(rows, word_seq, lexicon, phone_pdf, phone_ids, counts,
            allow_skip=True, verbose=False):
    """Word-level realign DP over ALL lexicon pronunciations.

    Model (captured-lattice verified):
      - every word phone unit spans m>=1 rows at cost 2P+(m-2)*Q (m=1 is
        the squeezed one-row unit, cost 2P-Q); phones can NOT be skipped;
      - junction/leading/trailing sil is optional (0 rows) or m>=1 rows;
      - emission per row = -0.5*(phone_act[row][pdf] - lnPrior[pdf]);
      - w1 adds R_COST per (word count + 1).
    Returns (w1, w2, None, None) or None when infeasible.
    """
    total = sum(counts)
    ln_prior = [math.log(c / total) for c in counts]
    n_rows = len(rows)
    sil_pdf = phone_pdf[phone_ids["sil"]]

    # pronunciation pdfs per word
    word_prons = []
    for word in word_seq:
        prons = lexicon.get(word) or [[]]
        plist = []
        for pron in prons:
            pdfs = []
            for pos, base in enumerate(pron):
                suf = suffixes(len(pron))[pos]
                name = f"{base}_{suf}"
                pid = phone_ids.get(name)
                if pid is None or pid not in phone_pdf:
                    pid = phone_ids.get(base)
                pdfs.append(phone_pdf.get(pid))
            plist.append(pdfs)
        word_prons.append(plist)

    n_words = len(word_seq)
    # S[wi] = {row: (w1, w2)} — words[0..wi) aligned, rows [0..row) consumed,
    # including the junction sil after word wi-1 (leading sil for wi=0).
    S = [dict() for _ in range(n_words + 1)]
    for r0, w1, w2 in _sil_options(rows, sil_pdf, 0, ln_prior):
        cur = S[0].get(r0)
        if cur is None or w1 + w2 < cur[0] + cur[1]:
            S[0][r0] = (w1, w2)
    INF = float("inf")
    for wi in range(n_words):
        for r0, (w1a, w2a) in S[wi].items():
            for pdfs in word_prons[wi]:
                if not pdfs:
                    ends = {0: (0.0, 0.0)}
                else:
                    ends = _align_phones(rows, pdfs, r0, ln_prior)
                for m, (w1p, w2p) in ends.items():
                    r1 = r0 + m
                    if wi + 1 < n_words:
                        sils = _sil_options(rows, sil_pdf, r1, ln_prior)
                    else:
                        sils = [s for s in
                                _sil_options(rows, sil_pdf, r1, ln_prior)
                                if s[0] == n_rows]
                    for r2, w1s, w2s in sils:
                        t1 = w1a + w1p + w1s
                        t2 = w2a + w2p + w2s
                        cur = S[wi + 1].get(r2)
                        if cur is None or t1 + t2 < cur[0] + cur[1]:
                            S[wi + 1][r2] = (t1, t2)
    final = S[n_words].get(n_rows)
    if final is None:
        return None
    w1 = final[0] + R_COST * (n_words + 1)
    return w1, final[1], None, None


def main():
    phone_pdf, phone_ids, counts = load_phone_model()
    lexicon = load_lexicon()
    sym = load_symbols()

    tag = sys.argv[1] if len(sys.argv) > 1 else "0039"
    dump = sys.argv[2] if len(sys.argv) > 2 else f"/tmp/pa{tag}.dump"
    trace = sys.argv[3] if len(sys.argv) > 3 else \
        f"traces/cutoff-{tag}fp.jsonl"
    pa = []
    for line in open(dump):
        if line.startswith("ph "):
            pa.append([float(x) for x in line.split()[2:]])
    rows, total_rows = phone_rows(pa, f"../data/aishell1-suite200/aishell_{tag}.wav")
    print(f"{tag}: local pa rows={len(pa)} realign rows={total_rows}")

    # capture the call-3 input lattice paths
    lat = None
    for line in open(trace):
        d = json.loads(line)
        if d.get("event") == "lattice_in" and d.get("call") == 3:
            lat = d
            break
    states = lat["states"]
    finals = {i for i, st in enumerate(states)
              if st["final"][0] != float("inf")}
    ab = {i: st["arcs"] for i, st in enumerate(states)}
    paths = []

    def dfs(s, acc):
        if len(paths) > 20:
            return
        if s in finals:
            paths.append(list(acc))
            return
        for a in ab.get(s, []):
            acc.append((a[0], a[2], a[3], a[5], a[6]))
            dfs(a[4], acc)
            acc.pop()
    dfs(0, [])

    for pi, p in enumerate(paths[:4]):
        words = [sym(a[0]) for a in p]
        # strip \suffix from symbols
        words = [w.split("\\")[0] for w in words]
        cap_w1 = sum(a[1] for a in p)
        cap_w2 = sum(a[2] for a in p)
        result = viterbi(rows, words, lexicon, phone_pdf, phone_ids,
                         counts)
        if result is None:
            print(f"path{pi}: viterbi failed")
            continue
        w1, w2, runs, units = result
        print(f"path{pi}: words={words}")
        print(f"  captured: w1={cap_w1:.4f} w2={cap_w2:.4f}")
        print(f"  model   : w1={w1:.4f} w2={w2:.4f} "
              f"(dw1={w1-cap_w1:+.4f} dw2={w2-cap_w2:+.4f})")


if __name__ == "__main__":
    main()
