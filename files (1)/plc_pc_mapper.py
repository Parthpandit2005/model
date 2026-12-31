#!/usr/bin/env python3
"""
PLC -> PC parameter mapper ("handshaking" model)
================================================

Learns, from historical_mappings.xlsx, how PLC tags are mapped to PC tags and
then maps a new PLC tag list using ONLY the tags found in pc_parameters.xlsx.

How it works
------------
1. Candidate retrieval  : for every PLC tag, a shortlist of PC tags (from the PC
                          parameter file only) is built from char-n-gram similarity,
                          "analogy" with similar historical PLC tags and exact
                          historical memory.
2. Pairwise ranker      : a LightGBM model scores every (PLC tag, PC tag) pair using
                          name similarity (fuzzy, abbreviation-aware, learned token
                          associations), data type, access, device, history memory.
3. One-to-one assignment: Hungarian algorithm so a PC tag is used at most once.
4. Confidence           : calibrated probability + status flag (High / Review / Low).

Usage
-----
  python plc_pc_mapper.py train    --history historical_mappings.xlsx --pc pc_parameters.xlsx --out mapper_model.joblib
  python plc_pc_mapper.py evaluate --history historical_mappings.xlsx --pc pc_parameters.xlsx
  python plc_pc_mapper.py predict  --model mapper_model.joblib --plc new_plc_list.xlsx --out mappings.xlsx [--pc pc_parameters.xlsx]

The PLC list needs the columns: Data Type, Access, PLC Parameter.
"""
import argparse
import re
import sys
import warnings
from collections import Counter, defaultdict

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
DT_VOC = ["Boolean", "Real", "Integer", "String"]
ACC_VOC = ["ReadOnly", "WriteOnly", "WriteAutomatically", "ReadWrite"]
DEV_GROUPS = ["Controller", "Application", "Energy Meter", "ItechDCPowerSupply", "Other"]

K_CHAR = 40       # shortlist size from char n-gram similarity
K_ANALOG = 25     # shortlist size from analogy score
N_NEIGH = 5       # neighbours used for analogy
HIGH_CONF = 0.60  # defaults, re-estimated from out-of-fold predictions at training time
REVIEW_CONF = 0.25

LGB_PARAMS = dict(
    objective="binary", n_estimators=350, learning_rate=0.05, num_leaves=31,
    min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=7,
)


# --------------------------------------------------------------------------- #
# Text normalisation
# --------------------------------------------------------------------------- #
_PREFIX_RE = re.compile(r"^(plctopc|pctoplc)\.", re.I)


def tokenize(raw):
    """-> (tokens, direction_code, dotted_flag).  direction: 0 none, 1 PLC->PC, 2 PC->PLC"""
    s = str(raw).strip()
    direction, dotted = 0, 0
    m = _PREFIX_RE.match(s)
    if m:
        dotted = 1
        direction = 1 if m.group(1).lower() == "plctopc" else 2
        s = s[m.end():]
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", s)       # camelCase
    s = re.sub(r"([A-Za-z])(\d)", r"\1_\2", s)       # letter|digit
    s = re.sub(r"(\d)([A-Za-z])", r"\1_\2", s)       # digit|letter
    toks = [t.lower() for t in re.split(r"[^A-Za-z0-9]+", s) if t]
    if toks and toks[0] in ("plc", "pc") and len(toks) > 1:
        if direction == 0:
            direction = 1 if toks[0] == "plc" else 2
        toks = toks[1:]
    return toks, direction, dotted


def alnum_key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def tok_match(a, b):
    """abbreviation-aware token equality"""
    if a == b:
        return True
    if a.isdigit() or b.isdigit():
        return False
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) < 2:
        return False
    if long_.startswith(short):
        return True
    if short[0] != long_[0]:
        return False
    it = iter(long_)                           # short is a subsequence of long (FLT in FAULT)
    return all(ch in it for ch in short)


def dev_group(d):
    d = str(d).strip()
    return d if d in DEV_GROUPS else "Other"


def code(v, voc):
    v = str(v).strip()
    return voc.index(v) if v in voc else len(voc)


def clean_df(df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("str"):
            df[c] = df[c].where(df[c].isna(), df[c].astype(str).str.strip())
    return df


def normalize_pc_df(df):
    """Accepts the PC parameter list (columns ID, Data type, Name, DisplayName and
    Device Name or Category).  Drops blank rows and merges rows that share the same
    (Name, Device) - they are the same tag with several IDs / data types."""
    df = clean_df(df)
    ren = {}
    for c in df.columns:
        k = re.sub(r"[^a-z]", "", str(c).lower())
        if k == "id":
            ren[c] = "ID"
        elif k in ("datatype", "type"):
            ren[c] = "Data type"
        elif k == "name":
            ren[c] = "Name"
        elif k == "displayname":
            ren[c] = "DisplayName"
        elif k in ("category", "devicename", "device"):
            ren[c] = "Device Name"
    df = df.rename(columns=ren)
    if "Name" not in df.columns:
        raise ValueError(f"PC parameter file needs a 'Name' column (found {list(df.columns)})")
    for c, dflt in (("ID", np.nan), ("Data type", "Unknown"), ("DisplayName", None), ("Device Name", "Other")):
        if c not in df.columns:
            df[c] = dflt
    df = df[df["Name"].notna() & (df["Name"].astype(str).str.len() > 0)].copy()
    df["DisplayName"] = df["DisplayName"].fillna(df["Name"])
    df["Data type"] = df["Data type"].fillna("Unknown")
    df["Device Name"] = df["Device Name"].fillna("Other")
    df["ID"] = pd.to_numeric(df["ID"], errors="coerce")
    rows = []
    for (nm, dv), g in df.groupby(["Name", "Device Name"], sort=False):
        idd = list(dict.fromkeys((None if pd.isna(i) else int(i), d) for i, d in zip(g["ID"], g["Data type"])))
        rows.append({"ID": idd[0][0], "Data type": idd[0][1], "Name": nm,
                     "DisplayName": g["DisplayName"].iloc[0], "Device Name": dv, "id_dt": idd})
    return pd.DataFrame(rows)


def standardise_plc_columns(df):
    """accept slightly different column spellings for the PLC input list"""
    ren = {}
    for c in df.columns:
        k = re.sub(r"[^a-z]", "", str(c).lower())
        if k in ("datatype", "type"):
            ren[c] = "Data Type"
        elif k == "access":
            ren[c] = "Access"
        elif k in ("plcparameter", "plctag", "plcparam", "parameter", "tag", "plcname", "name"):
            ren[c] = "PLC Parameter"
        elif k in ("pcparameter",):
            ren[c] = "PC Parameter"
        elif k in ("devicename", "device"):
            ren[c] = "Device Name"
        elif k in ("projectnumber", "project"):
            ren[c] = "Project number"
    df = df.rename(columns=ren)
    for need in ("Data Type", "Access", "PLC Parameter"):
        if need not in df.columns:
            raise ValueError(f"PLC list is missing the column '{need}' (found: {list(df.columns)})")
    return df


# --------------------------------------------------------------------------- #
# Candidate pool (pc_parameters.xlsx)
# --------------------------------------------------------------------------- #
class Pool:
    def __init__(self, pc_df, vec):
        pc = normalize_pc_df(pc_df).reset_index(drop=True)
        self.df = pc
        self.id_dt = pc["id_dt"].tolist()                     # [(id, data type), ...] per tag
        self.dt_codes = [list(dict.fromkeys(code(d, DT_VOC) for _, d in p)) for p in self.id_dt]
        self.n = len(pc)
        self.name = pc["Name"].astype(str).tolist()
        self.disp = pc["DisplayName"].astype(str).tolist()
        self.ids = [("" if pd.isna(i) else int(i)) for i in pc["ID"]]
        self.dt = pc["Data type"].astype(str).tolist()
        self.dev = pc["Device Name"].astype(str).tolist()
        self.dev_grp = [dev_group(d) for d in self.dev]
        self.tok = [tokenize(n)[0] for n in self.name]
        self.dtok = [tokenize(n)[0] for n in self.disp]
        self.tokstr = [" ".join(t) for t in self.tok]
        self.compact = ["".join(t) for t in self.tok]
        self.dcompact = ["".join(t) for t in self.dtok]
        self.key = [alnum_key(n) for n in self.name]
        self.dkey = [alnum_key(n) for n in self.disp]
        self.mat = vec.transform(self.tokstr)          # sparse tf-idf (n x V)
        self.key_to_idx = defaultdict(list)
        self.dkey_to_idx = defaultdict(list)
        for i, (k, dk) in enumerate(zip(self.key, self.dkey)):
            self.key_to_idx[k].append(i)
            self.dkey_to_idx[dk].append(i)

    def positives(self, truth_key, hist_device=None):
        """pool indices that equal the true PC parameter of a historical row"""
        if not truth_key:
            return []
        idx = list(self.key_to_idx.get(truth_key, [])) or list(self.dkey_to_idx.get(truth_key, []))
        if len(idx) > 1 and hist_device is not None:
            same = [i for i in idx if self.dev[i] == hist_device]
            idx = same or idx
        return idx


# --------------------------------------------------------------------------- #
# History statistics (memory + learned token associations), project-exclusion aware
# --------------------------------------------------------------------------- #
class HistStats:
    def __init__(self, hist):
        """hist: DataFrame with columns project, plc_key, plc_tok, tgt_key, tgt_tok, mapped(bool)"""
        self.ab, self.a, self.b = Counter(), Counter(), Counter()
        self.p_ab, self.p_a, self.p_b = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
        self.mem = defaultdict(set)         # (plc_key, tgt_key) -> projects
        self.plc_proj = defaultdict(set)    # plc_key -> projects where it was mapped
        self.unm_proj = defaultdict(set)    # plc_key -> projects where it had NO pc tag
        self.tgt_proj = defaultdict(set)    # tgt_key -> projects
        self.df_tok = Counter()             # token document frequency (for idf)
        self.n_docs = 0
        for r in hist.itertuples(index=False):
            p = r.project
            A = set(r.plc_tok)
            self.n_docs += 1
            for t in A:
                self.df_tok[t] += 1
            if not r.mapped:
                self.unm_proj[r.plc_key].add(p)
                continue
            B = set(r.tgt_tok)
            for t in B:
                self.df_tok[t] += 1
            self.plc_proj[r.plc_key].add(p)
            self.mem[(r.plc_key, r.tgt_key)].add(p)
            self.tgt_proj[r.tgt_key].add(p)
            for a in A:
                self.a[a] += 1
                self.p_a[p][a] += 1
            for b in B:
                self.b[b] += 1
                self.p_b[p][b] += 1
            for a in A:
                for b in B:
                    self.ab[(a, b)] += 1
                    self.p_ab[p][(a, b)] += 1

    def idf(self, t):
        return float(np.log((self.n_docs + 1) / (self.df_tok.get(t, 0) + 1)) + 1.0)

    @staticmethod
    def _cnt(proj_set, ex):
        return len(proj_set) - (1 if (ex is not None and ex in proj_set) else 0)

    def mem_counts(self, plc_key, tgt_key, ex):
        return (self._cnt(self.mem.get((plc_key, tgt_key), ()), ex),
                self._cnt(self.plc_proj.get(plc_key, ()), ex),
                self._cnt(self.unm_proj.get(plc_key, ()), ex),
                self._cnt(self.tgt_proj.get(tgt_key, ()), ex))


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class Mapper:
    def __init__(self):
        self.vec = None
        self.hist = None            # cleaned historical dataframe (with helper columns)
        self.stats = None
        self.dev_lr = None
        self.gbm = None
        self.pool = None
        self.pc_df = None
        self.feature_names = None
        self.calibrator = None
        self.thresholds = dict(high=HIGH_CONF, review=REVIEW_CONF)
        self.metrics = {}

    # ---------------------------------------------------------------- history prep
    @staticmethod
    def _prep_history(h):
        h = clean_df(h).reset_index(drop=True)
        h["mapped"] = h["PC Parameter"].notna() & (h["PC Parameter"].astype(str).str.len() > 0)
        pl = [tokenize(x) for x in h["PLC Parameter"]]
        h["plc_tok"] = [p[0] for p in pl]
        h["plc_dir"] = [p[1] for p in pl]
        h["plc_dot"] = [p[2] for p in pl]
        h["plc_key"] = ["".join(t) for t in h["plc_tok"]]
        h["plc_str"] = [" ".join(t) for t in h["plc_tok"]]
        h["tgt_tok"] = [tokenize(x)[0] if m else [] for x, m in zip(h["PC Parameter"], h["mapped"])]
        h["tgt_key"] = [alnum_key(x) if m else "" for x, m in zip(h["PC Parameter"], h["mapped"])]
        h["tgt_str"] = [" ".join(t) for t in h["tgt_tok"]]
        h["project"] = h["Project number"].astype(int)
        return h

    def _device_features(self, plc_str, dt, acc):
        X = self.vec.transform(plc_str)
        extra = np.zeros((len(plc_str), len(DT_VOC) + 1 + len(ACC_VOC) + 1))
        for i, (d, a) in enumerate(zip(dt, acc)):
            extra[i, code(d, DT_VOC)] = 1
            extra[i, len(DT_VOC) + 1 + code(a, ACC_VOC)] = 1
        return hstack([X, csr_matrix(extra)]).tocsr()

    # ---------------------------------------------------------------- fit
    def fit(self, hist_df, pc_df, evaluate=True, verbose=True):
        log = print if verbose else (lambda *a, **k: None)
        h = self._prep_history(hist_df)
        self.hist = h
        self.pc_df = normalize_pc_df(pc_df).reset_index(drop=True)

        # text vectoriser fitted on every name we know about
        corpus = list(h["plc_str"]) + list(h.loc[h["mapped"], "tgt_str"]) + \
            [" ".join(tokenize(n)[0]) for n in self.pc_df["Name"]]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=1)
        self.vec.fit(corpus)

        self.stats = HistStats(h)
        self.pool = Pool(self.pc_df, self.vec)

        # device prior model(s)
        h["dev_grp"] = [dev_group(d) for d in h["Device Name"]]
        Xd = self._device_features(h["plc_str"], h["Data Type"], h["Access"])
        y = h["dev_grp"].map(DEV_GROUPS.index).values
        self.dev_lr = LogisticRegression(C=5.0, max_iter=300).fit(Xd, y)
        log("[fit] building leave-one-project-out training pairs ...")
        dev_prob_lopo = np.zeros((len(h), len(DEV_GROUPS)))
        for p in sorted(h["project"].unique()):
            tr, te = (h["project"] != p).values, (h["project"] == p).values
            lr = LogisticRegression(C=5.0, max_iter=300).fit(Xd[tr], y[tr])
            pr = lr.predict_proba(Xd[te])
            dev_prob_lopo[np.ix_(te, lr.classes_)] = pr

        pairs, rec = self._build_pairs(h, dev_prob_lopo, lopo=True, with_labels=True, verbose=verbose)
        self.pairs_ = pairs
        self.recall_ = rec
        self.feature_names = [c for c in pairs.columns if c not in ("qid", "cid", "label", "project")]
        log(f"[fit] pairs: {len(pairs):,}  | shortlist recall on answerable rows: {rec:.3f}")

        if evaluate:
            self._cross_validate(h, pairs, verbose=verbose)

        log("[fit] training final ranker on all projects ...")
        self.gbm = lgb.LGBMClassifier(**LGB_PARAMS)
        self.gbm.fit(pairs[self.feature_names], pairs["label"],
                     categorical_feature=self._cat_features())
        return self

    def _cat_features(self):
        return [c for c in ("q_dt", "q_acc", "c_dt", "c_dev") if c in self.feature_names]

    # ---------------------------------------------------------------- pair building
    def _neighbours(self, q_vec, q_proj, lopo):
        """top neighbours among historical mapped rows (excluding same project when lopo)"""
        h = self.hist
        mapped_idx = np.where(h["mapped"].values)[0]
        Hm = self._hist_plc_mat[mapped_idx]
        S = (q_vec @ Hm.T).toarray().astype(np.float32)
        if lopo:
            same = (h["project"].values[mapped_idx][None, :] == np.asarray(q_proj)[:, None])
            S[same] = -1
        k = min(N_NEIGH, S.shape[1])
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        topS = np.take_along_axis(S, top, 1)
        order = np.argsort(-topS, axis=1)
        top = np.take_along_axis(top, order, 1)
        topS = np.take_along_axis(topS, order, 1)
        return mapped_idx[top], np.clip(topS, 0, None)

    def _build_pairs(self, q, dev_prob, lopo, with_labels, verbose=True, pool=None):
        """q: DataFrame with helper columns (plc_tok, plc_key, plc_str, plc_dir, plc_dot, Data Type, Access, project)"""
        pool = pool or self.pool
        st = self.stats
        h = self.hist
        n = len(q)
        if not hasattr(self, "_hist_plc_mat") or self._hist_plc_mat.shape[0] != len(h):
            self._hist_plc_mat = self.vec.transform(h["plc_str"])
            self._hist_tgt_mat = self.vec.transform(h["tgt_str"])

        q_vec = self.vec.transform(q["plc_str"])
        S_char = (q_vec @ pool.mat.T).toarray().astype(np.float32)             # n x M

        # analogy score: sim(q, hist_plc_j) * sim(cand, hist_target_j)
        projs = q["project"].values if lopo else np.full(n, -999)
        nb, nbS = self._neighbours(q_vec, projs, lopo)
        TC = (self._hist_tgt_mat @ pool.mat.T).toarray().astype(np.float32)  # H x M
        A_max = np.zeros((n, pool.n), np.float32)
        A_sum = np.zeros((n, pool.n), np.float32)
        for k in range(nb.shape[1]):
            contrib = TC[nb[:, k]] * nbS[:, k][:, None]
            A_max = np.maximum(A_max, contrib)
            A_sum += contrib

        rows = []
        idf_cache = {}

        def idf(t):
            v = idf_cache.get(t)
            if v is None:
                v = idf_cache[t] = st.idf(t)
            return v

        truth_keys = q["tgt_key"].values if with_labels else None
        hist_dev = q["Device Name"].values if (with_labels and "Device Name" in q.columns) else None
        recall_hit = recall_tot = 0

        plc_toks = q["plc_tok"].values
        plc_keys = q["plc_key"].values
        plc_strs = q["plc_str"].values
        dirs, dots = q["plc_dir"].values, q["plc_dot"].values
        dts, accs = q["Data Type"].values, q["Access"].values
        mapped = q["mapped"].values if "mapped" in q.columns else np.ones(n, bool)

        for i in range(n):
            ex = projs[i] if lopo else None
            A = list(dict.fromkeys(plc_toks[i]))
            Aset = set(A)
            pk = plc_keys[i]

            # ---- shortlist
            cand = set(np.argpartition(-S_char[i], K_CHAR - 1)[:K_CHAR].tolist()) if pool.n > K_CHAR else set(range(pool.n))
            cand |= set(np.argpartition(-A_max[i], K_ANALOG - 1)[:K_ANALOG].tolist()) if pool.n > K_ANALOG else set()
            # memory candidates (targets of the same PLC tag in other projects that exist in the pool)
            for j in self._mem_candidates(pk, pool, ex):
                cand.add(j)
            cand = sorted(cand)

            pos = set(pool.positives(truth_keys[i], hist_dev[i] if hist_dev is not None else None)) if with_labels and mapped[i] else set()
            if with_labels and pos:
                recall_tot += 1
                recall_hit += int(bool(pos & set(cand)))

            q_dt, q_acc = code(dts[i], DT_VOC), code(accs[i], ACC_VOC)
            idfA = {a: idf(a) for a in A}
            sumA = sum(idfA.values()) or 1.0
            numA = frozenset(a for a in A if a.isdigit())
            qcompact = pk
            cmax_char = float(S_char[i].max())
            cmax_an = float(A_max[i].max())

            for j in cand:
                B = list(dict.fromkeys(pool.tok[j]))
                Bset = set(B)
                inter = Aset & Bset
                idfB = {b: idf(b) for b in B}
                sumB = sum(idfB.values()) or 1.0
                f = {}
                f["qid"] = i
                f["cid"] = j
                f["label"] = 1 if j in pos else 0
                f["project"] = projs[i] if lopo else -1
                # similarity
                f["char_cos"] = S_char[i, j]
                f["analog_max"] = A_max[i, j]
                f["analog_sum"] = A_sum[i, j]
                f["fz_ratio"] = fuzz.ratio(qcompact, pool.compact[j])
                f["fz_partial"] = fuzz.partial_ratio(qcompact, pool.compact[j]) if qcompact and pool.compact[j] else 0
                f["fz_tset"] = fuzz.token_set_ratio(plc_strs[i], pool.tokstr[j])
                f["fz_tsort"] = fuzz.token_sort_ratio(plc_strs[i], pool.tokstr[j])
                f["fz_disp"] = fuzz.ratio(qcompact, pool.dcompact[j])
                # token overlap
                f["jacc"] = len(inter) / max(1, len(Aset | Bset))
                f["cont_c"] = len(inter) / max(1, len(Bset))
                f["cont_q"] = len(inter) / max(1, len(Aset))
                f["cont_c_w"] = sum(idfB[b] for b in inter) / sumB
                f["cont_q_w"] = sum(idfA[a] for a in inter) / sumA
                # abbreviation-aware coverage
                mb = [any(tok_match(a, b) for a in A) for b in B]
                ma = [any(tok_match(a, b) for b in B) for a in A]
                f["abbr_c"] = sum(mb) / max(1, len(B))
                f["abbr_q"] = sum(ma) / max(1, len(A))
                f["abbr_c_w"] = sum(idfB[b] for b, m in zip(B, mb) if m) / sumB
                f["abbr_q_w"] = sum(idfA[a] for a, m in zip(A, ma) if m) / sumA
                f["unm_c"] = len(B) - sum(mb)
                f["unm_q"] = len(A) - sum(ma)
                numB = frozenset(b for b in B if b.isdigit())
                f["num_state"] = (2 if not numA and not numB else 3 if (not numA or not numB)
                                  else 1 if numA == numB else 0)
                f["last_tok_eq"] = int(bool(A and B and tok_match(A[-1], B[-1])))
                f["first_tok_eq"] = int(bool(A and B and tok_match(A[0], B[0])))
                f["len_q"], f["len_c"] = len(A), len(B)
                # learned token association
                pa = self._assoc(A, B, idfA, idfB, ex)
                f.update(pa)
                # memory
                mc, mtot, munm, ctgt = st.mem_counts(pk, pool.key[j], ex)
                f["mem_cnt"], f["mem_tot"] = mc, mtot
                f["mem_frac"] = mc / mtot if mtot else 0.0
                f["q_prev_unmapped"] = munm
                f["cand_hist_proj"] = ctgt
                # categorical / structural
                f["q_dt"], f["q_acc"] = q_dt, q_acc
                dcs = pool.dt_codes[j]
                f["dt_match"] = int(q_dt in dcs)
                f["c_dt"] = q_dt if q_dt in dcs else dcs[0]
                f["c_ndt"] = len(dcs)
                f["c_dev"] = DEV_GROUPS.index(pool.dev_grp[j])
                f["dev_prob"] = dev_prob[i, f["c_dev"]]
                f["q_dir"], f["q_dot"] = dirs[i], dots[i]
                f["q_max_char"], f["q_max_analog"] = cmax_char, cmax_an
                rows.append(f)

        df = pd.DataFrame(rows)
        # within-query context features
        g = df.groupby("qid")
        for col in ("char_cos", "analog_max", "fz_ratio", "abbr_c_w", "assoc_q2c_w", "assoc_c2q_w"):
            df[f"{col}_rank"] = g[col].rank(ascending=False, method="min")
            df[f"{col}_gap"] = g[col].transform("max") - df[col]
        df["n_cand"] = g["cid"].transform("count")
        rec = recall_hit / recall_tot if recall_tot else float("nan")
        return df, rec

    def _mem_candidates(self, plc_key, pool, ex):
        out = []
        for tk, ps in self._mem_by_plc.get(plc_key, {}).items():
            if len(ps) - (1 if (ex is not None and ex in ps) else 0) > 0:
                out.extend(pool.key_to_idx.get(tk, []))
        return out

    @property
    def _mem_by_plc(self):
        if not hasattr(self, "_mem_by_plc_cache") or self._mem_by_plc_cache[0] is not self.stats:
            d = defaultdict(dict)
            for (pk, tk), ps in self.stats.mem.items():
                d[pk][tk] = ps
            self._mem_by_plc_cache = (self.stats, d)
        return self._mem_by_plc_cache[1]

    def _assoc(self, A, B, idfA, idfB, ex):
        st = self.stats
        ab, a_c, b_c = st.ab, st.a, st.b
        if ex is not None:
            pab, pa_c, pb_c = st.p_ab[ex], st.p_a[ex], st.p_b[ex]
        else:
            pab = pa_c = pb_c = {}
        ca = {a: a_c.get(a, 0) - pa_c.get(a, 0) for a in A}
        cb = {b: b_c.get(b, 0) - pb_c.get(b, 0) for b in B}
        # P(b|a) matrix
        best_q = {a: 0.0 for a in A}
        best_c = {b: 0.0 for b in B}
        for a in A:
            for b in B:
                c = ab.get((a, b), 0) - pab.get((a, b), 0)
                if c > 0:
                    pq = c / (ca[a] + 1.0)
                    pc = c / (cb[b] + 1.0)
                    if pq > best_q[a]:
                        best_q[a] = pq
                    if pc > best_c[b]:
                        best_c[b] = pc
        vq = list(best_q.values())
        vc = list(best_c.values())
        wq = sum(idfA[a] * best_q[a] for a in A) / (sum(idfA.values()) or 1.0)
        wc = sum(idfB[b] * best_c[b] for b in B) / (sum(idfB.values()) or 1.0)
        return {
            "assoc_q2c_mean": float(np.mean(vq)) if vq else 0.0,
            "assoc_q2c_min": float(np.min(vq)) if vq else 0.0,
            "assoc_q2c_w": wq,
            "assoc_c2q_mean": float(np.mean(vc)) if vc else 0.0,
            "assoc_c2q_min": float(np.min(vc)) if vc else 0.0,
            "assoc_c2q_w": wc,
        }

    # ---------------------------------------------------------------- CV
    def _cross_validate(self, h, pairs, verbose=True):
        log = print if verbose else (lambda *a, **k: None)
        log("[cv ] leave-one-project-out cross-validation ...")
        pairs = pairs.copy()
        pairs["oof"] = np.nan
        for p in sorted(h["project"].unique()):
            tr = pairs["project"] != p
            m = lgb.LGBMClassifier(**LGB_PARAMS)
            m.fit(pairs.loc[tr, self.feature_names], pairs.loc[tr, "label"],
                  categorical_feature=self._cat_features())
            pairs.loc[~tr, "oof"] = m.predict_proba(pairs.loc[~tr, self.feature_names])[:, 1]
        self.oof_pairs_ = pairs
        self.metrics = self._score_oof(h, pairs)
        self._fit_calibration(self.metrics.pop("_assign_table"))
        if verbose:
            self.print_metrics()

    def _assignment(self, pairs_p, n_q, probs_col="oof"):
        """one-to-one assignment inside one project/batch.  returns {qid: (cid, prob)}"""
        M = self.pool.n
        P = np.full((n_q, M), 1e-9)
        for q_, c_, p_ in zip(pairs_p["qid"].values, pairs_p["cid"].values, pairs_p[probs_col].values):
            P[q_, c_] = max(p_, 1e-9)
        r, c = linear_sum_assignment(-np.log(P))
        out = {}
        for qi, ci in zip(r, c):
            if P[qi, ci] > 1e-9:
                out[qi] = (ci, P[qi, ci])
        return out

    def _score_oof(self, h, pairs):
        h = h.reset_index(drop=True)
        rows = []
        for p in sorted(h["project"].unique()):
            idx = np.where(h["project"].values == p)[0]
            loc = {g: l for l, g in enumerate(idx)}
            sub = pairs[pairs["project"] == p].copy()
            sub["qid"] = sub["qid"].map(loc)
            sub = sub[sub["qid"].notna()]
            sub["qid"] = sub["qid"].astype(int)
            asg = self._assignment(sub, len(idx))
            top1 = sub.sort_values("oof", ascending=False).drop_duplicates("qid").set_index("qid")
            top3 = sub.sort_values("oof", ascending=False).groupby("qid").head(3)
            top3_hit = top3.groupby("qid")["label"].max()
            top5 = sub.sort_values("oof", ascending=False).groupby("qid").head(5)
            top5_hit = top5.groupby("qid")["label"].max()
            lab = sub.set_index(["qid", "cid"])["label"]
            for l, g in enumerate(idx):
                r = h.iloc[g]
                pos = self.pool.positives(r["tgt_key"], r["Device Name"]) if r["mapped"] else []
                t1 = top1.loc[l] if l in top1.index else None
                a_c, a_p = asg.get(l, (None, 0.0))
                rows.append(dict(
                    project=p, row=g, mapped=bool(r["mapped"]), answerable=bool(pos),
                    top1_ok=bool(t1 is not None and t1["label"] == 1),
                    top1_prob=float(t1["oof"]) if t1 is not None else 0.0,
                    top3_ok=bool(top3_hit.get(l, 0) == 1), top5_ok=bool(top5_hit.get(l, 0) == 1),
                    asg_cid=a_c, asg_prob=a_p,
                    asg_ok=bool(a_c is not None and lab.get((l, a_c), 0) == 1),
                ))
        t = pd.DataFrame(rows)
        ans = t[t["answerable"]]
        m = dict(
            n_rows=len(t), n_mapped=int(t["mapped"].sum()), n_answerable=int(len(ans)),
            answerable_share=len(ans) / max(1, int(t["mapped"].sum())),
            shortlist_recall=self.recall_,
            top1_answerable=ans["top1_ok"].mean(), top3_answerable=ans["top3_ok"].mean(),
            top5_answerable=ans["top5_ok"].mean(), assigned_answerable=ans["asg_ok"].mean(),
            assigned_all_rows=t["asg_ok"].mean(),
            per_project=ans.groupby("project")["asg_ok"].agg(["mean", "count"]).to_dict("index"),
            _assign_table=t,
        )
        return m

    def _fit_calibration(self, t):
        """isotonic calibration on out-of-fold assigned probabilities; correctness defined strictly:
        the assigned PC tag equals the historical one (rows whose truth is outside the pool = wrong)"""
        tt = t[t["asg_cid"].notna()]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        iso.fit(tt["asg_prob"].values, tt["asg_ok"].astype(float).values)
        self.calibrator = iso
        cal = iso.predict(tt["asg_prob"].values)
        tt = tt.assign(cal=cal)
        # thresholds: High = calibrated precision >= 0.90 ; Review >= 0.50
        def thr(target):
            best = None
            for th in np.linspace(0.05, 0.99, 95):
                sel = tt[tt["cal"] >= th]
                if len(sel) >= 30 and sel["asg_ok"].mean() >= target:
                    best = th
                    break
            return best
        hi, rv = thr(0.90), thr(0.50)
        self.thresholds = dict(high=hi if hi is not None else 0.9, review=rv if rv is not None else 0.4)
        self.metrics["calibration"] = {}
        for name, lo in (("high", self.thresholds["high"]), ("review", self.thresholds["review"])):
            sel = tt[tt["cal"] >= lo]
            self.metrics["calibration"][name] = dict(
                threshold=float(lo), coverage_of_mapped=len(sel) / max(1, int(t["mapped"].sum())),
                precision=float(sel["asg_ok"].mean()) if len(sel) else float("nan"), n=int(len(sel)))
        self.metrics["oof_table"] = t

    def print_metrics(self):
        m = self.metrics
        print("\n================ leave-one-project-out results ================")
        print(f"rows with a PC tag in history        : {m['n_mapped']}")
        print(f"  ...whose true PC tag is in the PC file ('answerable'): {m['n_answerable']} ({m['answerable_share']:.1%})")
        print(f"shortlist recall (answerable rows)   : {m['shortlist_recall']:.3f}")
        print(f"Top-1 accuracy   (answerable)        : {m['top1_answerable']:.3f}")
        print(f"Top-3 accuracy   (answerable)        : {m['top3_answerable']:.3f}")
        print(f"Top-5 accuracy   (answerable)        : {m['top5_answerable']:.3f}")
        print(f"After 1-to-1 assignment (answerable) : {m['assigned_answerable']:.3f}")
        print(f"Strict end-to-end, all rows          : {m['assigned_all_rows']:.3f}  (cap = answerable share)")
        for k, v in m.get("calibration", {}).items():
            print(f"  {k:6s} conf >= {v['threshold']:.2f}: precision {v['precision']:.3f}, covers {v['coverage_of_mapped']:.1%} of mapped rows (n={v['n']})")
        print("per-project accuracy (answerable, after assignment):")
        for p, d in m["per_project"].items():
            print(f"   project {p:>2}: {d['mean']:.3f}  (n={int(d['count'])})")

    # ---------------------------------------------------------------- predict
    def predict(self, plc_df, pc_df=None, assign=True, top_k=3):
        plc = standardise_plc_columns(clean_df(plc_df)).reset_index(drop=True)
        plc["PLC Parameter"] = plc["PLC Parameter"].astype(str)
        pool = self.pool if pc_df is None else Pool(pc_df, self.vec)
        q = plc.copy()
        q["PC Parameter"] = np.nan
        q = self._prep_query(q)
        Xd = self._device_features(q["plc_str"], q["Data Type"], q["Access"])
        dev_prob = np.zeros((len(q), len(DEV_GROUPS)))
        dev_prob[:, self.dev_lr.classes_] = self.dev_lr.predict_proba(Xd)

        pairs, _ = self._build_pairs(q, dev_prob, lopo=False, with_labels=False, pool=pool, verbose=False)
        pairs["prob"] = self.gbm.predict_proba(pairs[self.feature_names])[:, 1]

        asg = {}
        if assign:
            M = pool.n
            Pm = np.full((len(q), M), 1e-9)
            for a, b, c in zip(pairs["qid"].values, pairs["cid"].values, pairs["prob"].values):
                Pm[a, b] = max(c, 1e-9)
            r, c = linear_sum_assignment(-np.log(Pm))
            asg = {qi: ci for qi, ci in zip(r, c) if Pm[qi, ci] > 1e-9}

        ranked = {qid: g.sort_values("prob", ascending=False) for qid, g in pairs.groupby("qid")}
        out = []
        for i in range(len(q)):
            g = ranked.get(i)
            rec = dict(plc[["Data Type", "Access", "PLC Parameter"]].iloc[i])
            if g is None or g.empty:
                rec.update({"Suggested PC Parameter": "", "PC ID": "", "PC Data Type": "", "Other IDs (same tag)": "",
                            "Confidence": 0.0, "Status": "No match"})
                out.append(rec)
                continue
            top = g.head(max(top_k, 1))
            chosen = asg.get(i, int(top.iloc[0]["cid"])) if assign else int(top.iloc[0]["cid"])
            raw = float(g.loc[g["cid"] == chosen, "prob"].iloc[0]) if (g["cid"] == chosen).any() else 0.0
            conf = float(self.calibrator.predict([raw])[0]) if self.calibrator is not None else raw
            status = ("High confidence" if conf >= self.thresholds["high"]
                      else "Review" if conf >= self.thresholds["review"] else "Low - no good match")
            qdt = str(plc["Data Type"].iloc[i]).strip()
            idd = pool.id_dt[chosen]
            pick = next((p_ for p_ in idd if p_[1] == qdt), idd[0])     # prefer the ID whose data type matches
            others = ", ".join(str(a_) for a_, _ in idd if a_ != pick[0] and a_ is not None)
            rec.update({
                "Suggested PC Parameter": pool.name[chosen], "PC ID": "" if pick[0] is None else pick[0],
                "Other IDs (same tag)": others,
                "Confidence": round(conf, 3), "Status": status,
            })
            alts = [c for c in top["cid"].astype(int).tolist() if c != chosen][: top_k - 1]
            for n_, c in enumerate(alts, start=2):
                rec[f"Alt {n_}"] = pool.name[c]
                rec[f"Alt {n_} ID"] = pool.ids[c]
            out.append(rec)
        return pd.DataFrame(out)

    def _prep_query(self, q):
        q = q.copy()
        pl = [tokenize(x) for x in q["PLC Parameter"]]
        q["plc_tok"] = [p[0] for p in pl]
        q["plc_dir"] = [p[1] for p in pl]
        q["plc_dot"] = [p[2] for p in pl]
        q["plc_key"] = ["".join(t) for t in q["plc_tok"]]
        q["plc_str"] = [" ".join(t) for t in q["plc_tok"]]
        q["project"] = -1
        q["mapped"] = True
        return q


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "evaluate"):
        s = sub.add_parser(name)
        s.add_argument("--history", required=True)
        s.add_argument("--pc", required=True)
        s.add_argument("--out", default="mapper_model.joblib")
        s.add_argument("--report", default="oof_predictions.xlsx")
    s = sub.add_parser("predict")
    s.add_argument("--model", required=True)
    s.add_argument("--plc", required=True)
    s.add_argument("--pc", default=None, help="optional: a newer pc_parameters.xlsx (default: the one used for training)")
    s.add_argument("--out", default="mappings.xlsx")
    s.add_argument("--no-assign", action="store_true", help="disable one-to-one assignment")
    a = ap.parse_args(argv)

    if a.cmd in ("train", "evaluate"):
        hist = pd.read_excel(a.history)
        pc = pd.read_excel(a.pc)
        m = Mapper().fit(hist, pc, evaluate=True)
        if a.cmd == "train":
            keep = m.metrics.pop("oof_table", None)
            m.pairs_ = None
            m.oof_pairs_ = None
            joblib.dump(m, a.out, compress=3)
            print(f"[done] model saved to {a.out}")
            m.metrics["oof_table"] = keep
        t = m.metrics.get("oof_table")
        if t is not None:
            h = m.hist
            res = h[["project", "Data Type", "Access", "PLC Parameter", "PC Parameter", "Device Name"]].copy()
            res["PC Parameter"] = res["PC Parameter"].astype(object)
            t = t.set_index("row")
            res["Predicted (held-out project)"] = [m.pool.name[int(t.loc[i, "asg_cid"])] if i in t.index and pd.notna(t.loc[i, "asg_cid"]) else "" for i in res.index]
            res["Raw prob"] = [t.loc[i, "asg_prob"] if i in t.index else 0 for i in res.index]
            res["Confidence"] = np.round(m.calibrator.predict(res["Raw prob"].values), 3)
            res["True tag in PC file?"] = [bool(t.loc[i, "answerable"]) if i in t.index else False for i in res.index]
            res["Correct"] = [bool(t.loc[i, "asg_ok"]) if i in t.index else False for i in res.index]
            res.drop(columns=["Raw prob"]).to_excel(a.report, index=False)
            print(f"[done] out-of-fold predictions written to {a.report}")
    else:
        m = joblib.load(a.model)
        plc = pd.read_excel(a.plc)
        pc = pd.read_excel(a.pc) if a.pc else None
        res = m.predict(plc, pc_df=pc, assign=not a.no_assign)
        res.to_excel(a.out, index=False)
        print(res["Status"].value_counts().to_string())
        print(f"[done] {len(res)} PLC tags mapped -> {a.out}")


if __name__ == "__main__":
    main()
