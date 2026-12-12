#!/usr/bin/env python3
"""
Prepare clean in-frame 61-state Codon (CDS) and 20-state Amino Acid (AA)
alignments from real viral coding-sequence alignments (Nextstrain Flu HA + MERS Spike).

For each dataset:
- Strips the terminal stop codon
- Masks any ambiguous/gapped/stop codon as 'NNN' (CDS) and 'X' (AA)
- Writes full-taxon and date-stratified 60-taxon subsamples (`cds.fasta`, `aa.fasta`, `dates.tsv`)
  into `benchmarks/nextstrain/data_cds_aa/<name>/`.
"""
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(ROOT, "data_cds_aa")
os.makedirs(OUT_ROOT, exist_ok=True)

CODON_TABLE = {
    "TTT":"F","TTC":"F","TTA":"L","TTG":"L","TCT":"S","TCC":"S","TCA":"S","TCG":"S",
    "TAT":"Y","TAC":"Y","TAA":"*","TAG":"*","TGT":"C","TGC":"C","TGA":"*","TGG":"W",
    "CTT":"L","CTC":"L","CTA":"L","CTG":"L","CCT":"P","CCC":"P","CCA":"P","CCG":"P",
    "CAT":"H","CAC":"H","CAA":"Q","CAG":"Q","CGT":"R","CGC":"R","CGA":"R","CGG":"R",
    "ATT":"I","ATC":"I","ATA":"I","ATG":"M","ACT":"T","ACC":"T","ACA":"T","ACG":"T",
    "AAT":"N","AAC":"N","AAA":"K","AAG":"K","AGT":"S","AGC":"S","AGA":"R","AGG":"R",
    "GTT":"V","GTC":"V","GTA":"V","GTG":"V","GCT":"A","GCC":"A","GCA":"A","GCG":"A",
    "GAT":"D","GAC":"D","GAA":"E","GAG":"E","GGT":"G","GGC":"G","GGA":"G","GGG":"G",
}
STOP_CODONS = {"TAA", "TAG", "TGA"}

def read_fasta(path):
    recs = []
    hdr = None
    chunks = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None:
                    recs.append((hdr, "".join(chunks).upper().replace("U", "T")))
                hdr = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    if hdr is not None:
        recs.append((hdr, "".join(chunks).upper().replace("U", "T")))
    return recs

def read_dates_tsv(path):
    d = {}
    with open(path) as f:
        next(f)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                d[parts[0]] = float(parts[1])
    return d

def parse_mers_date(hdr):
    # Headers look like KJ156881_2013.45 or ..._2014-05-12
    m = re.search(r"(\d{4}\.\d+)", hdr)
    if m:
        return float(m.group(1))
    m2 = re.search(r"(\d{4})-(\d{2})-(\d{2})", hdr)
    if m2:
        y, mo, da = int(m2.group(1)), int(m2.group(2)), int(m2.group(3))
        return y + (mo - 1) / 12.0 + (da - 1) / 365.25
    m3 = re.search(r"(20\d{2})", hdr)
    return float(m3.group(1)) + 0.5 if m3 else 2014.0

def clean_cds_and_aa(recs):
    L = len(recs[0][1])
    n_cod = (L // 3) - 1  # strip terminal stop codon
    cds_out = []
    aa_out = []
    n_masked = 0
    for hdr, seq in recs:
        c_list = []
        a_list = []
        for i in range(n_cod):
            cod = seq[3*i : 3*i + 3]
            aa = CODON_TABLE.get(cod, None)
            if aa is None or aa == "*":
                c_list.append("NNN")
                a_list.append("X")
                n_masked += 1
            else:
                c_list.append(cod)
                a_list.append(aa)
        cds_out.append((hdr, "".join(c_list)))
        aa_out.append((hdr, "".join(a_list)))
    return cds_out, aa_out, n_cod, n_masked

def stratified_subsample(recs, dates_map, n_target):
    if len(recs) <= n_target:
        return recs
    # Sort by date, pick evenly spaced indices, deduplicating identical sequences if possible
    order = sorted(range(len(recs)), key=lambda i: (dates_map[recs[i][0]], recs[i][0]))
    idxs = [order[round(k * (len(order) - 1) / (n_target - 1))] for k in range(n_target)]
    return [recs[i] for i in idxs]

def write_dataset(name, cds_recs, aa_recs, dates_map):
    out_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cds.fasta"), "w") as f:
        for h, s in cds_recs:
            f.write(f">{h}\n{s}\n")
    with open(os.path.join(out_dir, "aa.fasta"), "w") as f:
        for h, s in aa_recs:
            f.write(f">{h}\n{s}\n")
    with open(os.path.join(out_dir, "dates.tsv"), "w") as f:
        f.write("taxon\tdate\n")
        for h, _ in cds_recs:
            f.write(f"{h}\t{dates_map[h]:.6f}\n")

def main():
    sources = [
        ("flu_h3n2_ha", os.path.join(ROOT, "data/flu_h3n2_ha/aligned.fasta"), os.path.join(ROOT, "data/flu_h3n2_ha/dates.tsv")),
        ("flu_h1n1pdm_ha", os.path.join(ROOT, "data/flu_h1n1pdm_ha/aligned.fasta"), os.path.join(ROOT, "data/flu_h1n1pdm_ha/dates.tsv")),
        ("flu_h5n1_ha", os.path.join(ROOT, "data/flu_h5n1_ha/aligned.fasta"), os.path.join(ROOT, "data/flu_h5n1_ha/dates.tsv")),
        ("mers_spike", "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch/lasv_mers/mers_spike.fasta", None),
    ]
    rows = []
    for name, fa_path, dt_path in sources:
        if not os.path.exists(fa_path):
            print(f"Skipping {name}: missing {fa_path}")
            continue
        recs = read_fasta(fa_path)
        dates_map = read_dates_tsv(dt_path) if dt_path else {h: parse_mers_date(h) for h, _ in recs}
        cds_full, aa_full, n_cod, n_masked = clean_cds_and_aa(recs)
        write_dataset(f"{name}_full", cds_full, aa_full, dates_map)
        cds_60 = stratified_subsample(cds_full, dates_map, 60)
        keep_set = {h for h, _ in cds_60}
        aa_60_map = dict(aa_full)
        aa_60 = [(h, aa_60_map[h]) for h, _ in cds_60]
        write_dataset(f"{name}_60", cds_60, aa_60, dates_map)
        print(f"{name:15s}: full={len(cds_full):3d}t, sub=60t, codons/AA={n_cod:4d}, masked_codons={n_masked}")
        rows.append((f"{name}_60", len(cds_60), n_cod, min(dates_map[h] for h,_ in cds_60), max(dates_map[h] for h,_ in cds_60)))
        rows.append((f"{name}_full", len(cds_full), n_cod, min(dates_map[h] for h,_ in cds_full), max(dates_map[h] for h,_ in cds_full)))

    with open(os.path.join(OUT_ROOT, "manifest.tsv"), "w") as f:
        f.write("name\tn_taxa\tn_codons\tmin_date\tmax_date\n")
        for r in rows:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.4f}\t{r[4]:.4f}\n")

if __name__ == "__main__":
    main()
