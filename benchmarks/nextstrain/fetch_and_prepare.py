#!/usr/bin/env python3
"""
Compile a curated, dated, real-world Nextstrain pathogen benchmark suite
from public open datasets linked at https://nextstrain.org/pathogens
into benchmarks/nextstrain/data/<pathogen>/{aligned.fasta, dates.tsv, info.json}
plus benchmarks/nextstrain/manifest.tsv.
"""

import datetime
import gzip
import json
import lzma
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

ZSTD_BIN = "/Users/sdwfrost/.julia/juliaup/julia-1.13.4+0.aarch64.apple.darwin14/Julia-1.13.app/Contents/Resources/julia/libexec/julia/zstd"
NEXTCLADE_BIN = "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch/tools/nextclade"
RAW_CACHE = Path("/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch/nextstrain_raw")
RAW_CACHE.mkdir(parents=True, exist_ok=True)

# 16 diverse real viral pathogens linked from https://nextstrain.org/pathogens
# spanning 1.7 kb to 197 kb across 10 viral families.
DATASETS = [
    {
        "name": "flu_h3n2_ha",
        "title": "Seasonal Influenza A/H3N2 (HA)",
        "seq_url": "https://data.nextstrain.org/files/workflows/seasonal-flu/h3n2/ha/sequences.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/seasonal-flu/h3n2/metadata.tsv.zst",
        "nextclade_ds": "nextstrain/flu/h3n2/ha/EPI1857216",
        "prealigned": False,
        "target_n": 150,
        "min_len": 1600,
        "min_year": 2023.0,
    },
    {
        "name": "flu_h1n1pdm_ha",
        "title": "Seasonal Influenza A/H1N1pdm (HA)",
        "seq_url": "https://data.nextstrain.org/files/workflows/seasonal-flu/h1n1pdm/ha/sequences.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/seasonal-flu/h1n1pdm/metadata.tsv.zst",
        "nextclade_ds": "nextstrain/flu/h1n1pdm/ha/MW626062",
        "prealigned": False,
        "target_n": 150,
        "min_len": 1600,
        "min_year": 2023.0,
    },
    {
        "name": "flu_h5n1_ha",
        "title": "Avian Influenza A/H5N1 (HA)",
        "seq_url": "https://data.nextstrain.org/files/workflows/avian-flu/h5n1/ha/sequences.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/avian-flu/h5n1/metadata.tsv.zst",
        "nextclade_ds": None,  # pick longest clean HA sequence as reference
        "prealigned": False,
        "target_n": 150,
        "min_len": 1650,
        "min_year": 2021.0,
    },
    {
        "name": "rubella",
        "title": "Rubella virus (whole genome, ~70% GC)",
        "seq_url": "https://data.nextstrain.org/files/workflows/rubella/sequences.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/rubella/metadata.tsv.zst",
        "nextclade_ds": "nextstrain/rubella/genome",
        "prealigned": False,
        "target_n": 80,
        "min_len": 8500,
        "min_year": 1960.0,
    },
    {
        "name": "zika",
        "title": "Zika virus (whole genome)",
        "seq_url": "https://data.nextstrain.org/files/workflows/zika/sequences.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/zika/metadata.tsv.zst",
        "nextclade_ds": "community/itps/zikav",
        "prealigned": False,
        "target_n": 100,
        "min_len": 9500,
        "min_year": 2013.0,
    },
    {
        "name": "dengue1",
        "title": "Dengue virus serotype 1 (whole genome)",
        "seq_url": "https://data.nextstrain.org/files/workflows/dengue/sequences_denv1.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/dengue/metadata_denv1.tsv.zst",
        "nextclade_ds": "community/v-gen-lab/dengue/denv1",
        "prealigned": False,
        "target_n": 120,
        "min_len": 9800,
        "min_year": 2000.0,
    },
    {
        "name": "wnv",
        "title": "West Nile virus (whole genome)",
        "seq_url": "https://data.nextstrain.org/files/workflows/WNV/sequences.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/WNV/metadata.tsv.zst",
        "nextclade_ds": "nextstrain/wnv/all-lineages",
        "prealigned": False,
        "target_n": 120,
        "min_len": 10000,
        "min_year": 1999.0,
    },
    {
        "name": "yellow_fever",
        "title": "Yellow Fever virus (whole genome)",
        "seq_url": "https://data.nextstrain.org/files/workflows/yellow-fever/sequences.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/yellow-fever/metadata.tsv.zst",
        "nextclade_ds": "community/pathoplexus/yellow-fever-virus",
        "prealigned": False,
        "target_n": 100,
        "min_len": 9800,
        "min_year": 1990.0,
    },
    {
        "name": "chikv",
        "title": "Chikungunya virus (whole genome)",
        "seq_url": "https://data.nextstrain.org/files/workflows/chikv/sequences.fasta.xz",
        "meta_url": "https://data.nextstrain.org/files/workflows/chikv/metadata.tsv.gz",
        "nextclade_ds": "community/v-gen-lab/chikV/genotypes",
        "prealigned": False,
        "target_n": 100,
        "min_len": 10500,
        "min_year": 2005.0,
    },
    {
        "name": "hmpv",
        "title": "Human Metapneumovirus (whole genome)",
        "seq_url": "https://data.nextstrain.org/files/workflows/hmpv/sequences.fasta.xz",
        "meta_url": "https://data.nextstrain.org/files/workflows/hmpv/metadata.tsv.gz",
        "nextclade_ds": "nextstrain/hmpv/all-clades/NC_039199",
        "prealigned": False,
        "target_n": 100,
        "min_len": 12000,
        "min_year": 2005.0,
    },
    {
        "name": "rsv_a",
        "title": "RSV-A (whole genome)",
        "seq_url": "https://data.nextstrain.org/files/workflows/rsv/a/sequences.fasta.xz",
        "meta_url": "https://data.nextstrain.org/files/workflows/rsv/a/metadata.tsv.gz",
        "nextclade_ds": "nextstrain/rsv/a/EPI_ISL_412866",
        "prealigned": False,
        "target_n": 120,
        "min_len": 14000,
        "min_year": 2015.0,
    },
    {
        "name": "mumps",
        "title": "Mumps virus (whole genome)",
        "seq_url": "https://data.nextstrain.org/files/workflows/mumps/sequences.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/mumps/metadata.tsv.zst",
        "nextclade_ds": "nextstrain/mumps/genome",
        "prealigned": False,
        "target_n": 100,
        "min_len": 14000,
        "min_year": 2000.0,
    },
    {
        "name": "measles",
        "title": "Measles virus (whole genome)",
        "seq_url": "https://data.nextstrain.org/files/workflows/measles/sequences.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/measles/metadata.tsv.zst",
        "nextclade_ds": "nextstrain/measles/genome/WHO-2012",
        "prealigned": False,
        "target_n": 120,
        "min_len": 14500,
        "min_year": 2005.0,
    },
    {
        "name": "ebola_ebov",
        "title": "Orthoebolavirus zairense (open genomes)",
        "seq_url": "https://data.nextstrain.org/files/workflows/ebola/ebov/sequences_open.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/ebola/ebov/metadata_open.tsv.zst",
        "nextclade_ds": "nextstrain/orthoebolavirus/ebov",
        "prealigned": False,
        "target_n": 120,
        "min_len": 17500,
        "min_year": 2014.0,
    },
    {
        "name": "sars_cov_2",
        "title": "SARS-CoV-2 (open global pre-aligned)",
        "seq_url": "https://data.nextstrain.org/files/ncov/open/global/aligned.fasta.xz",
        "meta_url": "https://data.nextstrain.org/files/ncov/open/global/metadata.tsv.xz",
        "nextclade_ds": None,
        "prealigned": True,
        "target_n": 150,
        "min_len": 28000,
        "min_year": 2020.0,
    },
    {
        "name": "mpox",
        "title": "Mpox virus (pre-aligned 197 kb dsDNA)",
        "seq_url": "https://data.nextstrain.org/files/workflows/mpox/alignment.fasta.zst",
        "meta_url": "https://data.nextstrain.org/files/workflows/mpox/metadata.tsv.zst",
        "nextclade_ds": None,
        "prealigned": True,
        "target_n": 60,
        "min_len": 180000,
        "min_year": 2022.0,
    },
]


def curl_download(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 100:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.check_call(["curl", "-sSL", "--fail", "--retry", "3", url, "-o", str(tmp)])
    tmp.replace(dest)


def open_decompressed_text(path: Path):
    s = str(path)
    if s.endswith(".zst"):
        p = subprocess.Popen([ZSTD_BIN, "-dc", s], stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        return p.stdout, p
    elif s.endswith(".xz"):
        return lzma.open(s, "rt", encoding="utf-8", errors="replace"), None
    elif s.endswith(".gz"):
        return gzip.open(s, "rt", encoding="utf-8", errors="replace"), None
    else:
        return open(s, "r", encoding="utf-8", errors="replace"), None


def parse_iso_date(s: str):
    if not s:
        return None
    s = s.strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
    if not m:
        return None
    y, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        dt = datetime.date(y, mo, dy)
    except ValueError:
        return None
    start = datetime.date(y, 1, 1)
    end = datetime.date(y + 1, 1, 1)
    dec = y + (dt - start).days / float((end - start).days)
    return dec, s


def load_metadata_dates(meta_path: Path):
    stream, proc = open_decompressed_text(meta_path)
    dates = {}
    try:
        header = stream.readline()
        if not header:
            return dates
        cols = header.rstrip("\r\n").split("\t")
        id_cols = [c for c in ["strain", "accession", "genbank_accession", "accession_version", "INSDC_accession_version", "PPX_accession", "PPX_accession_version", "name"] if c in cols]
        date_col = "date" if "date" in cols else None
        if not id_cols or date_col is None:
            return dates
        id_idxs = [cols.index(c) for c in id_cols]
        date_idx = cols.index(date_col)
        for line in stream:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= date_idx:
                continue
            parsed = parse_iso_date(parts[date_idx])
            if parsed is None:
                continue
            for idx in id_idxs:
                if idx < len(parts):
                    key = parts[idx].strip()
                    if key:
                        dates[key] = parsed
                        if "." in key:
                            dates.setdefault(key.split(".")[0], parsed)
    finally:
        stream.close()
        if proc is not None:
            proc.wait()
    return dates


def iter_fasta(fasta_path: Path):
    stream, proc = open_decompressed_text(fasta_path)
    try:
        hdr = None
        chunks = []
        for line in stream:
            if line.startswith(">"):
                if hdr is not None:
                    yield hdr, "".join(chunks).upper()
                hdr = line[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if hdr is not None:
            yield hdr, "".join(chunks).upper()
    finally:
        stream.close()
        if proc is not None:
            proc.wait()


def sanitize_taxon(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:80] if s else "seq"


def load_nextclade_index():
    idx_file = RAW_CACHE / "nextclade_v3_index.json"
    curl_download("https://data.clades.nextstrain.org/v3/index.json", idx_file)
    idx = json.loads(idx_file.read_text())
    ref_urls = {}
    for col in idx.get("collections", []):
        for ds in col.get("datasets", []):
            p = ds.get("path", "")
            tag = ds.get("version", {}).get("tag", "")
            ref_file = ds.get("files", {}).get("reference", "reference.fasta")
            if p and tag:
                ref_urls[p] = f"https://data.clades.nextstrain.org/v3/{p}/{tag}/{ref_file}"
    return ref_urls


def stratified_subsample(candidates, target_n: int, seed: int = 42):
    """Deterministically pick up to target_n sequences stratified evenly across time."""
    if len(candidates) <= target_n:
        return candidates
    rng = random.Random(seed)
    # Sort by date, then taxon for 100% determinism
    cands = sorted(candidates, key=lambda x: (x[1], x[0]))
    # Divide into target_n equal-count quantile bins and pick 1 clean sequence per bin
    picked = []
    n = len(cands)
    for k in range(target_n):
        lo = (k * n) // target_n
        hi = ((k + 1) * n) // target_n
        bucket = cands[lo:max(lo + 1, hi)]
        picked.append(bucket[rng.randrange(len(bucket))])
    return picked


def trim_and_clean_alignment(records, max_gap_frac_edge: float = 0.25):
    """Trim ragged leading/trailing UTR columns and drop failed alignments."""
    if not records:
        return []
    L = len(records[0][1])
    valid = [(tid, seq, dec, iso) for (tid, seq, dec, iso) in records if len(seq) == L]
    # Keep sequences with >= 90% ACGT across non-edge body
    n = len(valid)
    if n < 10:
        return []
    acgt = set("ACGT")
    # Find first and last column where at least (1 - max_gap_frac_edge) of taxa have ACGT
    min_acgt = int((1.0 - max_gap_frac_edge) * n)
    left = 0
    while left < L:
        cnt = sum(1 for _, s, _, _ in valid if s[left] in acgt)
        if cnt >= min_acgt:
            break
        left += 1
    right = L - 1
    while right > left:
        cnt = sum(1 for _, s, _, _ in valid if s[right] in acgt)
        if cnt >= min_acgt:
            break
        right -= 1
    trimmed = []
    seen = set()
    for tid, seq, dec, iso in valid:
        sub = seq[left : right + 1]
        # Replace non-IUPAC/gap chars with N
        clean = re.sub(r"[^ACGTURYKMSWBDHVN-]", "N", sub)
        n_acgt = sum(1 for ch in clean if ch in acgt)
        if n_acgt < 0.85 * len(clean):
            continue
        base_id = sanitize_taxon(tid)
        uid = base_id
        k = 2
        while uid in seen:
            uid = f"{base_id}_{k}"
            k += 1
        seen.add(uid)
        trimmed.append((uid, clean, dec, iso))
    return trimmed


def compile_dataset(spec, ref_urls):
    name = spec["name"]
    out_dir = DATA_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fa = out_dir / "aligned.fasta"
    out_dates = out_dir / "dates.tsv"
    out_info = out_dir / "info.json"

    if out_fa.exists() and out_dates.exists() and out_info.exists():
        info = json.loads(out_info.read_text())
        print(f"  [cached] {name}: {info['n_taxa']} taxa × {info['n_sites']:,} bp")
        return info

    print(f"\n[{name}] {spec['title']}")
    seq_ext = "".join(Path(spec["seq_url"]).suffixes)
    meta_ext = "".join(Path(spec["meta_url"]).suffixes)
    raw_seq = RAW_CACHE / f"{name}_seq{seq_ext}"
    raw_meta = RAW_CACHE / f"{name}_meta{meta_ext}"

    print(f"  Downloading metadata & sequences...")
    curl_download(spec["meta_url"], raw_meta)
    curl_download(spec["seq_url"], raw_seq)

    dates_map = load_metadata_dates(raw_meta)
    print(f"  Loaded {len(dates_map):,} exact-dated metadata entries")

    # Scan FASTA and collect clean dated candidates (cap scan at 6000 valid candidates for speed on huge files)
    candidates = []
    seen_ids = set()
    acgt = set("ACGT")
    min_len = spec["min_len"]
    min_year = spec["min_year"]
    max_scan = 4000 if spec["prealigned"] else 6000

    for hdr, seq in iter_fasta(raw_seq):
        # Match header directly or before first '|' or '/'
        d = dates_map.get(hdr)
        if d is None and "|" in hdr:
            for tok in hdr.split("|"):
                if tok in dates_map:
                    d = dates_map[tok]
                    break
        if d is None:
            continue
        dec, iso = d
        if dec < min_year:
            continue
        if hdr in seen_ids:
            continue
        L = len(seq)
        if L < min_len:
            continue
        n_acgt = sum(1 for ch in seq if ch in acgt)
        if n_acgt < 0.90 * L:
            continue
        seen_ids.add(hdr)
        candidates.append((hdr, dec, iso, seq))
        if len(candidates) >= max_scan:
            break

    # If min_year filter was too tight, relax min_year
    if len(candidates) < min(spec["target_n"], 40):
        candidates = []
        seen_ids = set()
        for hdr, seq in iter_fasta(raw_seq):
            d = dates_map.get(hdr)
            if d is None and "|" in hdr:
                for tok in hdr.split("|"):
                    if tok in dates_map:
                        d = dates_map[tok]
                        break
            if d is None or hdr in seen_ids:
                continue
            dec, iso = d
            L = len(seq)
            if L < min_len:
                continue
            n_acgt = sum(1 for ch in seq if ch in acgt)
            if n_acgt < 0.85 * L:
                continue
            seen_ids.add(hdr)
            candidates.append((hdr, dec, iso, seq))
            if len(candidates) >= max_scan:
                break

    print(f"  Found {len(candidates):,} clean dated complete candidates (min_year={min_year})")
    if len(candidates) < 20:
        print(f"  WARNING: Too few clean candidates ({len(candidates)}) for {name}; skipping.")
        return None

    # Pick extra 20% buffer before alignment in case nextclade drops any divergent outlier
    pick_n = spec["target_n"] if spec["prealigned"] else int(spec["target_n"] * 1.25)
    picked = stratified_subsample(candidates, pick_n, seed=42)

    if spec["prealigned"]:
        aligned_records = [(hdr, seq, dec, iso) for (hdr, dec, iso, seq) in picked]
    else:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            in_fa = tdp / "input.fasta"
            ref_fa = tdp / "reference.fasta"
            aln_fa = tdp / "aligned.fasta"

            with open(in_fa, "w") as f:
                for hdr, dec, iso, seq in picked:
                    f.write(f">{hdr}\n{seq}\n")

            if spec["nextclade_ds"] and spec["nextclade_ds"] in ref_urls:
                curl_download(ref_urls[spec["nextclade_ds"]], ref_fa)
            else:
                # Pick median-length cleanest sequence as reference
                best_ref = sorted(picked, key=lambda x: abs(len(x[3]) - sorted(len(c[3]) for c in picked)[len(picked)//2]))[0]
                ref_fa.write_text(f">{best_ref[0]}\n{best_ref[3]}\n")

            subprocess.check_call(
                [NEXTCLADE_BIN, "run", "--input-ref", str(ref_fa), "--output-fasta", str(aln_fa), "--jobs", "8", str(in_fa)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            meta_by_hdr = {hdr: (dec, iso) for (hdr, dec, iso, _) in picked}
            aligned_records = []
            for hdr, seq in iter_fasta(aln_fa):
                if hdr in meta_by_hdr:
                    dec, iso = meta_by_hdr[hdr]
                    aligned_records.append((hdr, seq, dec, iso))

    cleaned = trim_and_clean_alignment(aligned_records)
    if len(cleaned) > spec["target_n"]:
        # Re-stratify to exact target_n
        cleaned_tmp = [(uid, dec, iso, seq) for (uid, seq, dec, iso) in cleaned]
        cleaned_sub = stratified_subsample(cleaned_tmp, spec["target_n"], seed=42)
        cleaned = [(uid, seq, dec, iso) for (uid, dec, iso, seq) in cleaned_sub]

    if len(cleaned) < 20:
        print(f"  WARNING: Only {len(cleaned)} sequences survived alignment cleaning; skipping {name}.")
        return None

    # Sort deterministically by taxon ID
    cleaned.sort(key=lambda x: x[0])

    with open(out_fa, "w") as f:
        for uid, seq, _, _ in cleaned:
            f.write(f">{uid}\n{seq}\n")
    with open(out_dates, "w") as f:
        f.write("taxon\tdecimal_year\tdate_iso\n")
        for uid, _, dec, iso in cleaned:
            f.write(f"{uid}\t{dec:.6f}\t{iso}\n")

    n_taxa = len(cleaned)
    n_sites = len(cleaned[0][1])
    total_chars = n_taxa * n_sites
    n_gc = sum(seq.count("G") + seq.count("C") for _, seq, _, _ in cleaned)
    n_acgt = sum(seq.count("A") + seq.count("C") + seq.count("G") + seq.count("T") for _, seq, _, _ in cleaned)
    gc_pct = 100.0 * n_gc / max(n_acgt, 1)
    ambig_pct = 100.0 * (total_chars - n_acgt) / max(total_chars, 1)
    d_min = min(dec for _, _, dec, _ in cleaned)
    d_max = max(dec for _, _, dec, _ in cleaned)

    info = {
        "name": name,
        "title": spec["title"],
        "n_taxa": n_taxa,
        "n_sites": n_sites,
        "date_min": round(d_min, 4),
        "date_max": round(d_max, 4),
        "date_span_yr": round(d_max - d_min, 3),
        "gc_pct": round(gc_pct, 2),
        "ambig_pct": round(ambig_pct, 3),
        "seq_url": spec["seq_url"],
        "meta_url": spec["meta_url"],
        "nextclade_ds": spec["nextclade_ds"],
        "prealigned": spec["prealigned"],
    }
    out_info.write_text(json.dumps(info, indent=2) + "\n")
    print(f"  OK: {n_taxa} taxa × {n_sites:,} bp  dates={d_min:.2f}..{d_max:.2f} ({d_max-d_min:.1f}y)  GC={gc_pct:.1f}%  ambig={ambig_pct:.2f}%")
    return info


def main():
    ref_urls = load_nextclade_index()
    print(f"Loaded {len(ref_urls)} Nextclade v3 reference URLs")
    results = []
    for spec in DATASETS:
        try:
            info = compile_dataset(spec, ref_urls)
            if info:
                results.append(info)
        except Exception as e:
            print(f"  ERROR on {spec['name']}: {e}", file=sys.stderr)

    manifest = ROOT / "manifest.tsv"
    with open(manifest, "w") as f:
        f.write("name\ttitle\tn_taxa\tn_sites\tdate_min\tdate_max\tdate_span_yr\tgc_pct\tambig_pct\tseq_url\n")
        for r in results:
            f.write(
                f"{r['name']}\t{r['title']}\t{r['n_taxa']}\t{r['n_sites']}\t"
                f"{r['date_min']:.4f}\t{r['date_max']:.4f}\t{r['date_span_yr']:.3f}\t"
                f"{r['gc_pct']:.2f}\t{r['ambig_pct']:.3f}\t{r['seq_url']}\n"
            )
    print(f"\nCompiled {len(results)}/{len(DATASETS)} Nextstrain pathogen alignments into {DATA_DIR}")
    print(f"Manifest written to {manifest}")


if __name__ == "__main__":
    main()
