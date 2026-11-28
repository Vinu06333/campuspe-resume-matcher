import re
from functools import lru_cache
import numpy as np
import pandas as pd

# ---------------- skill list (extend this later) ----------------
SKILLS = list(dict.fromkeys("""
python,java,javascript,typescript,c++,c#,golang,rust,ruby,php,swift,kotlin,scala,r programming,rstudio,matlab,
sql,nosql,mysql,postgresql,mongodb,redis,oracle,sql server,sqlite,cassandra,elasticsearch,
html,css,react,angular,vue,node.js,express.js,django,flask,fastapi,spring boot,spring framework,.net,asp.net,laravel,
rest api,graphql,microservices,docker,kubernetes,aws,azure,gcp,terraform,ansible,jenkins,ci/cd,git,github,gitlab,jira,
linux,unix,bash,shell scripting,agile,scrum,devops,machine learning,deep learning,nlp,computer vision,tensorflow,pytorch,
keras,scikit-learn,pandas,numpy,spark,hadoop,kafka,airflow,etl,data warehouse,data modeling,data analysis,
data visualization,statistics,tableau,power bi,excel,looker,snowflake,bigquery,a/b testing,big data,hive,databricks,
mlops,feature engineering,regression,classification,clustering,time series,forecasting,generative ai,llm,langchain,opencv,
android,ios,react native,flutter,selenium,junit,test automation,unit testing,qa,manual testing,
cybersecurity,penetration testing,networking,tcp/ip,firewall,vmware,itil,
sap,salesforce,erp,crm,project management,product management,business analysis,stakeholder management,leadership,
communication,team management,customer service,sales,marketing,seo,content writing,social media,digital marketing,
google analytics,accounting,financial analysis,budgeting,auditing,tally,quickbooks,recruitment,payroll,hr,
supply chain,logistics,procurement,autocad,solidworks,photoshop,figma,illustrator,ui/ux,wireframing,prototyping,
embedded systems,c programming,rtos,plc,vhdl,verilog,iot,blockchain,solidity,
sdlc,oop,data structures,algorithms,system design,api,json,xml,web services,hibernate,maven,gradle,nginx,rabbitmq,
grafana,prometheus,power query,vba,ssis,ssrs,informatica,talend
""".replace("\n", "").split(",")))
ALIASES = {"javascript": ["js"], "kubernetes": ["k8s"], "postgresql": ["postgres"],
           "react": ["reactjs", "react.js"], "node.js": ["nodejs"], "golang": ["go lang"],
           "scikit-learn": ["sklearn"], "power bi": ["powerbi"], "machine learning": ["ml models"]}

PATTERNS = []
for s in SKILLS:
    terms = [s] + ALIASES.get(s, [])
    pat = "|".join(re.escape(t) for t in terms)
    PATTERNS.append((s, re.compile(r"(?<![a-z0-9+#])(?:" + pat + r")(?![a-z0-9+#])")))

@lru_cache(maxsize=None)
def extract_skills(text):
    t = text.lower()
    return frozenset(s for s, p in PATTERNS if p.search(t))

# ---------------- mandatory vs preferred in a job description ----------------
PREF = re.compile(r"preferred|nice to have|good to have|a plus|bonus|desirable|ideally|advantage|optional", re.I)

@lru_cache(maxsize=None)
def split_jd(jd):
    mand, pref = set(), set()
    for seg in re.split(r"[\n\r•;]|(?<=[.!?])\s+", jd):
        found = extract_skills(seg)
        (pref if PREF.search(seg) else mand).update(found)
    pref -= mand
    return frozenset(mand), frozenset(pref)

# ---------------- experience ----------------
YEARS = re.compile(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)", re.I)

def req_years(jd):
    v = [int(x) for x in YEARS.findall(jd) if int(x) <= 20]
    return max(v) if v else np.nan

def cand_years(res):
    v = [int(x) for x in YEARS.findall(res) if int(x) <= 40]
    yrs = [int(y) for y in re.findall(r"\b(19[89]\d|20[0-2]\d)\b", res) if int(y) <= 2026]
    span = min(max(yrs) - min(yrs), 40) if len(yrs) >= 2 else 0
    best = max(v + [span])
    return best if best > 0 else np.nan

# ---------------- education ----------------
EDU = [(4, r"\bph\.?\s?d\b|doctorate|doctoral"),
       (3, r"\bmaster|\bm\.?sc\b|\bmba\b|\bm\.?tech\b|\bmca\b"),
       (2, r"\bbachelor|\bb\.?sc\b|\bb\.?tech\b|\bbba\b|\bbca\b|\bb\.e\b|undergraduate"),
       (1, r"\bdiploma\b|associate degree|\bhigh school\b")]

def edu_level(text, how):
    found = [lvl for lvl, pat in EDU if re.search(pat, text, re.I)]
    return how(found) if found else np.nan

def _diff(a, b):
    return np.nan if (pd.isna(a) or pd.isna(b)) else a - b

def _ratio(a, b):
    return a / b if b else np.nan

# ---------------- one resume + one job -> features + details ----------------
def analyze_pair(resume, jd):
    r = extract_skills(resume)
    mand, pref = split_jd(jd)
    jd_all = mand | pref
    mm, pm = r & mand, r & pref
    resume_known = len(r) > 0   # no skills found = UNKNOWN, not a mismatch

    ry, cy = req_years(jd), cand_years(resume)
    re_, ce = edu_level(jd, min), edu_level(resume, max)

    f = {
        "jd_n_skills": len(jd_all), "jd_n_mand": len(mand), "jd_n_pref": len(pref),
        "res_n_skills": len(r), "mand_matched": len(mm),
        "mand_missing": len(mand) - len(mm) if resume_known else np.nan,
        "mand_coverage": _ratio(len(mm), len(mand)) if resume_known else np.nan,
        "pref_coverage": _ratio(len(pm), len(pref)) if resume_known else np.nan,
        "all_coverage": _ratio(len(r & jd_all), len(jd_all)) if resume_known else np.nan,
        "skill_jaccard": _ratio(len(r & jd_all), len(r | jd_all)),
        "req_years": ry, "cand_years": cy, "exp_gap": _diff(cy, ry),
        "req_edu": re_, "cand_edu": ce, "edu_gap": _diff(ce, re_),
        "resume_words": len(resume.split()), "jd_words": len(jd.split()),
    }
    details = {"matched_skills": sorted(r & jd_all),
               "missing_mandatory": sorted(mand - r) if resume_known else [],
               "resume_skills_found": resume_known,
               "required_years": None if pd.isna(ry) else int(ry),
               "candidate_years": None if pd.isna(cy) else int(cy)}
    return f, details

# ---------------- build feature files for train and test ----------------
def build(split):
    df = pd.read_csv(f"data/processed/{split}.csv")
    sim = pd.read_csv(f"data/processed/{split}_sim.csv")
    assert (df["resume_id"].values == sim["resume_id"].values).all()
    rows = [analyze_pair(r, j)[0] for r, j in zip(df["resume_text"], df["job_description_text"])]
    feats = pd.DataFrame(rows)
    feats["emb_cos"], feats["tfidf_cos"] = sim["emb_cos"], sim["tfidf_cos"]
    out = pd.concat([df[["resume_id", "jd_id", "label_id"]], feats], axis=1)
    out.to_csv(f"data/processed/{split}_feat.csv", index=False)
    return out

if __name__ == "__main__":
    tr, te = build("train"), build("test")
    cols = [c for c in tr.columns if c not in ("resume_id", "jd_id", "label_id")]
    print("train", tr.shape, "test", te.shape)
    print("\n=== Share of rows with UNKNOWN (empty) value ===")
    print(tr[cols].isna().mean().round(2).to_string())
    print("\n=== Mean of key features by label (0=No, 1=Potential, 2=Good) ===")
    print(tr.groupby("label_id")[["mand_coverage", "all_coverage", "exp_gap", "emb_cos", "tfidf_cos", "res_n_skills"]].mean().round(2))
    print("\n=== Spearman correlation with label ===")
    print(tr[cols + ["label_id"]].corr(method="spearman")["label_id"].drop("label_id").sort_values().round(2).to_string())