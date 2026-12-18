"""Resume-to-Job Matcher (Capstone) — Day 30 of the daily AI & CS mini-projects.

Matches one resume against several job descriptions and ranks the jobs,
using only the Python standard library: no installs, no API keys, no
paid services. This is the capstone of the 30-day series, so it puts
earlier pieces together — TF-IDF (Days 14/27), cosine similarity
(Day 18), keyword/skill matching (Day 24) and a small web app
(Days 19/20, here with the stdlib ``http.server`` instead of Flask).

How the score works
-------------------
1. **TF-IDF + cosine similarity** (from scratch): the resume and every
   job description become TF-IDF vectors over unigrams + bigrams
   (sublinear term frequency, smoothed inverse document frequency,
   L2-normalised). Cosine similarity measures how much vocabulary they
   share, weighting rare, specific words (``tensorflow``) far above
   common ones (``team``).
2. **Skill extraction**: a built-in vocabulary of ~60 skills with
   aliases (``ml`` -> machine learning, ``sklearn`` -> scikit-learn)
   is matched against both texts, giving matched and missing skills
   per job plus a skill-coverage ratio.
3. **Blended match %** = 50% TF-IDF cosine + 50% skill coverage.
   It is a ranking score, not a probability of getting hired.

Honest limits: this is keyword/TF-IDF matching, not semantic
understanding. It cannot tell that "built churn models" implies
machine learning unless the words appear, synonyms outside the alias
list are missed, and keyword stuffing can game it. The sample resume
and jobs are synthetic. Real systems add embeddings, section parsing
and human review on top of exactly this kind of baseline.

Usage
-----
    python resume_job_matcher.py --demo
    python resume_job_matcher.py --demo --json
    python resume_job_matcher.py --resume sample_resume.txt --jobs sample_jobs.json
    python resume_job_matcher.py --serve --port 8000   # then open http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# ---------------------------------------------------------------------------
# Text basics
# ---------------------------------------------------------------------------

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "our", "that", "the",
    "their", "this", "to", "we", "will", "with", "you", "your", "who",
    "work", "working", "experience", "years", "year", "team", "role",
    "job", "candidate", "required", "requirements", "skills", "skill",
    "strong", "good", "ability", "including", "etc", "using", "use",
    "used", "build", "building", "develop", "development", "design",
}

_TOKEN_RE = re.compile(r"[a-z][a-z0-9+#]*")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, stopwords and 1-letter tokens removed.

    Keeps ``c++`` / ``c#`` intact; ``node.js`` and ``scikit-learn``
    split into parts here (skill extraction handles the full forms).
    """
    if not text:
        return []
    return [
        tok for tok in _TOKEN_RE.findall(text.lower())
        if tok not in STOPWORDS and len(tok) >= 2
    ]


def terms(text: str) -> list[str]:
    """Unigrams + adjacent bigrams, so 'machine learning' is a term too."""
    tokens = tokenize(text)
    bigrams = [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
    return tokens + bigrams


# ---------------------------------------------------------------------------
# TF-IDF + cosine similarity, from scratch
# ---------------------------------------------------------------------------

def compute_idf(documents: list[str]) -> dict[str, float]:
    """Smoothed IDF: ln((1 + N) / (1 + df)) + 1 for every term."""
    n = len(documents)
    doc_freq: Counter[str] = Counter()
    for doc in documents:
        doc_freq.update(set(terms(doc)))
    return {
        term: math.log((1 + n) / (1 + df)) + 1.0
        for term, df in doc_freq.items()
    }


def tfidf_vector(text: str, idf: dict[str, float]) -> dict[str, float]:
    """Sublinear-TF * IDF vector, L2-normalised ({} for empty text)."""
    counts = Counter(t for t in terms(text) if t in idf)
    if not counts:
        return {}
    vector = {
        term: (1.0 + math.log(count)) * idf[term]
        for term, count in counts.items()
    }
    norm = math.sqrt(sum(v * v for v in vector.values()))
    if norm == 0:
        return {}
    return {term: v / norm for term, v in vector.items()}


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine of two L2-normalised sparse vectors, clamped to [0, 1]."""
    if not a or not b:
        return 0.0
    smaller, larger = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(value * larger.get(term, 0.0) for term, value in smaller.items())
    return max(0.0, min(1.0, dot))


def top_shared_terms(
    a: dict[str, float], b: dict[str, float], limit: int = 5
) -> list[str]:
    """Terms contributing most to the cosine score (the 'why')."""
    shared = [
        (a[term] * b[term], term) for term in a.keys() & b.keys()
    ]
    shared.sort(reverse=True)
    return [term for _, term in shared[:limit]]


# ---------------------------------------------------------------------------
# Skill extraction
# ---------------------------------------------------------------------------

# Canonical skill -> aliases. Matching is whole-phrase and
# case-insensitive, so "javascript" never counts as "java" and
# "mysql" never counts as "sql".
SKILLS: dict[str, list[str]] = {
    "python": ["python"],
    "java": ["java"],
    "javascript": ["javascript", "js"],
    "typescript": ["typescript"],
    "c++": ["c++"],
    "c#": ["c#"],
    "go": ["golang"],
    "rust": ["rust"],
    "php": ["php"],
    "ruby": ["ruby"],
    "swift": ["swift"],
    "kotlin": ["kotlin"],
    "sql": ["sql"],
    "mysql": ["mysql"],
    "postgresql": ["postgresql", "postgres"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "sqlite": ["sqlite"],
    "html": ["html"],
    "css": ["css"],
    "react": ["react", "reactjs"],
    "angular": ["angular"],
    "vue": ["vue", "vuejs"],
    "node.js": ["node.js", "nodejs"],
    "flask": ["flask"],
    "django": ["django"],
    "fastapi": ["fastapi"],
    "rest api": ["rest api", "restful", "rest apis"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "natural language processing": ["natural language processing", "nlp"],
    "computer vision": ["computer vision"],
    "data analysis": ["data analysis", "data analytics"],
    "data visualization": ["data visualization", "data visualisation"],
    "statistics": ["statistics", "statistical analysis"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch"],
    "keras": ["keras"],
    "opencv": ["opencv"],
    "excel": ["excel", "spreadsheets"],
    "power bi": ["power bi"],
    "tableau": ["tableau"],
    "git": ["git", "github"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "linux": ["linux"],
    "ci/cd": ["ci/cd", "continuous integration", "continuous delivery"],
    "testing": ["unit testing", "pytest", "test automation"],
    "agile": ["agile", "scrum"],
    "android": ["android"],
    "ios": ["ios"],
    "flutter": ["flutter"],
    "figma": ["figma"],
    "seo": ["seo"],
    "communication": ["communication"],
    "project management": ["project management"],
}


def _normalize_for_skills(text: str) -> str:
    """Lowercase; hyphens/underscores/slashes become spaces.

    Keeps ``+``, ``#`` and ``.`` so c++, c# and node.js still match.
    ``ci/cd`` therefore normalises to ``ci cd`` on both sides.
    """
    lowered = re.sub(r"[-_/]", " ", text.lower())
    return re.sub(r"\s+", " ", lowered)


def _skill_patterns() -> list[tuple[str, re.Pattern[str]]]:
    patterns = []
    for canonical, aliases in SKILLS.items():
        for alias in aliases:
            norm = _normalize_for_skills(alias)
            # The dot in the lookbehind stops the "js" alias matching
            # inside "node.js"; a trailing dot is allowed so a skill
            # at the end of a sentence ("I know Python.") still counts.
            pattern = re.compile(
                r"(?<![a-z0-9+#.])" + re.escape(norm) + r"(?![a-z0-9+#])"
            )
            patterns.append((canonical, pattern))
    return patterns


_SKILL_PATTERNS = _skill_patterns()


def extract_skills(text: str) -> set[str]:
    """Canonical skills mentioned in *text* (aliases resolved)."""
    if not text:
        return set()
    normalized = _normalize_for_skills(text)
    return {
        canonical
        for canonical, pattern in _SKILL_PATTERNS
        if pattern.search(normalized)
    }


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

@dataclass
class MatchResult:
    title: str
    company: str
    match_percent: float
    tfidf_cosine: float
    skill_coverage: float
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    top_shared_terms: list[str] = field(default_factory=list)
    verdict: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def verdict_for(match_percent: float) -> str:
    if match_percent >= 60:
        return "Strong match"
    if match_percent >= 40:
        return "Moderate match"
    if match_percent >= 20:
        return "Weak match"
    return "Poor match"


def _validate_jobs(jobs: list[dict]) -> None:
    if not jobs:
        raise ValueError("at least one job is required")
    if len(jobs) > 50:
        raise ValueError("at most 50 jobs per request")
    for job in jobs:
        if not isinstance(job, dict):
            raise ValueError("each job must be an object with title/description")
        if not str(job.get("description", "")).strip():
            raise ValueError(
                f"job {job.get('title', '?')!r} has an empty description"
            )


def match_resume(resume: str, jobs: list[dict]) -> list[MatchResult]:
    """Rank *jobs* against *resume*, best match first.

    Each job is a dict with ``title``, optional ``company`` and a
    ``description``. The IDF table is built over the resume plus all
    job descriptions, so words appearing in every job count for less.
    """
    if not resume or not resume.strip():
        raise ValueError("resume text is empty")
    _validate_jobs(jobs)

    # Title counts too: "Backend Python Developer" is a real signal
    # even when the description never repeats the word Python.
    descriptions = [
        f"{job.get('title', '')}. {job['description']}" for job in jobs
    ]
    idf = compute_idf([resume] + descriptions)
    resume_vector = tfidf_vector(resume, idf)
    resume_skills = extract_skills(resume)

    results: list[MatchResult] = []
    for job, description in zip(jobs, descriptions):
        job_vector = tfidf_vector(description, idf)
        cosine = cosine_similarity(resume_vector, job_vector)
        job_skills = extract_skills(description)
        matched = sorted(resume_skills & job_skills)
        missing = sorted(job_skills - resume_skills)
        coverage = len(matched) / len(job_skills) if job_skills else 0.0
        percent = round(100.0 * (0.5 * cosine + 0.5 * coverage), 1)
        results.append(MatchResult(
            title=str(job.get("title", "Untitled job")),
            company=str(job.get("company", "")),
            match_percent=percent,
            tfidf_cosine=round(cosine, 4),
            skill_coverage=round(coverage, 4),
            matched_skills=matched,
            missing_skills=missing,
            top_shared_terms=top_shared_terms(resume_vector, job_vector),
            verdict=verdict_for(percent),
        ))
    # Best first; title as a deterministic tie-breaker.
    results.sort(key=lambda r: (-r.match_percent, r.title))
    return results


def format_report(results: list[MatchResult]) -> str:
    lines = ["Resume-to-Job Matcher — ranked results", "=" * 44]
    for rank, r in enumerate(results, start=1):
        where = f" @ {r.company}" if r.company else ""
        lines.append(f"\n{rank}. {r.title}{where} — {r.match_percent:.1f}% ({r.verdict})")
        lines.append(
            f"   TF-IDF cosine {r.tfidf_cosine:.3f} | "
            f"skill coverage {r.skill_coverage * 100:.0f}% "
            f"({len(r.matched_skills)} matched, {len(r.missing_skills)} missing)"
        )
        lines.append(f"   Matched: {', '.join(r.matched_skills) or 'none'}")
        lines.append(f"   Missing: {', '.join(r.missing_skills) or 'none'}")
        if r.top_shared_terms:
            lines.append(f"   Top shared terms: {', '.join(r.top_shared_terms)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Synthetic sample data (also saved as sample_resume.txt / sample_jobs.json)
# ---------------------------------------------------------------------------

SAMPLE_RESUME = """\
Alex Khan — Machine Learning Engineer
Summary: Python developer focused on machine learning and data analysis.
Built classification and regression models with scikit-learn, pandas and
numpy; cleaned messy datasets with SQL and pandas; shipped a Flask REST
API serving model predictions. Comfortable with git, Docker, unit
testing and Linux. Projects: spam classifier (Naive Bayes), house price
prediction (linear regression), sentiment analysis with NLP, and an ATS
resume checker. Strong communication; presented results to non-technical
stakeholders with data visualization dashboards.
Skills: Python, SQL, machine learning, scikit-learn, pandas, numpy,
Flask, REST API, git, Docker, NLP, data analysis, data visualization,
statistics, unit testing, Linux, communication.
"""

SAMPLE_JOBS: list[dict] = [
    {
        "title": "Machine Learning Engineer",
        "company": "DataWorks",
        "description": (
            "Build machine learning models in Python with scikit-learn, "
            "pandas and numpy. Clean data with SQL, run experiments, and "
            "serve predictions through a Flask REST API. Docker and git "
            "required; statistics and data analysis skills essential. "
            "TensorFlow or PyTorch experience is a plus."
        ),
    },
    {
        "title": "Data Analyst",
        "company": "Insight Labs",
        "description": (
            "Analyse business data with SQL, Excel and Python. Build "
            "dashboards in Power BI or Tableau, apply statistics, and "
            "present data visualization findings to stakeholders. "
            "Communication skills matter as much as technical ones."
        ),
    },
    {
        "title": "Backend Python Developer",
        "company": "CloudNine",
        "description": (
            "Design REST APIs with Django or Flask and PostgreSQL. "
            "Write unit testing suites with pytest, ship with Docker "
            "and CI/CD on AWS, and keep services healthy on Linux. "
            "Redis and Kubernetes experience welcome."
        ),
    },
    {
        "title": "Frontend Developer",
        "company": "PixelStudio",
        "description": (
            "Build responsive interfaces with React, TypeScript, HTML "
            "and CSS. Turn Figma designs into components, consume REST "
            "APIs, and care about SEO and accessibility."
        ),
    },
    {
        "title": "DevOps Engineer",
        "company": "InfraCore",
        "description": (
            "Own CI/CD pipelines, Kubernetes clusters and Docker images "
            "across AWS and Azure. Automate Linux infrastructure, monitor "
            "services, and support agile teams shipping daily."
        ),
    },
]


# ---------------------------------------------------------------------------
# Web layer (stdlib http.server — no Flask dependency)
# ---------------------------------------------------------------------------

MAX_BODY_BYTES = 200_000


def handle_match_payload(payload: object) -> tuple[int, dict]:
    """Pure request logic for POST /api/match: (status, JSON-able dict).

    Body: {"resume": "...", "jobs": [{"title": ..., "description": ...}]}
    ``jobs`` may be omitted, in which case the sample jobs are used.
    """
    if not isinstance(payload, dict):
        return 400, {"error": "request body must be a JSON object"}
    resume = payload.get("resume", "")
    if not isinstance(resume, str) or not resume.strip():
        return 400, {"error": "field 'resume' (non-empty string) is required"}
    jobs = payload.get("jobs", SAMPLE_JOBS)
    if not isinstance(jobs, list):
        return 400, {"error": "field 'jobs' must be a list"}
    try:
        results = match_resume(resume, jobs)
    except ValueError as exc:
        return 400, {"error": str(exc)}
    return 200, {
        "resume_skills": sorted(extract_skills(resume)),
        "results": [r.to_dict() for r in results],
    }


def render_homepage(sample_resume: str = SAMPLE_RESUME) -> str:
    """The single page: paste a resume, get ranked sample-job matches."""
    escaped = html.escape(sample_resume)
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8">
<title>Resume-to-Job Matcher — Day 30</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem; }}
textarea {{ width: 100%; height: 220px; }}
button {{ padding: .6rem 1.2rem; font-size: 1rem; cursor: pointer; }}
.card {{ border: 1px solid #ccc; border-radius: 8px; padding: 1rem; margin: 1rem 0; }}
.missing {{ color: #b00; }} .matched {{ color: #070; }}
</style></head>
<body>
<h1>Resume-to-Job Matcher</h1>
<p>TF-IDF + skill matching against {len(SAMPLE_JOBS)} sample jobs,
computed locally by a stdlib-only Python server. Keyword matching,
not semantic understanding — see the README for honest limits.</p>
<label for="resume">Your resume (plain text)</label>
<textarea id="resume">{escaped}</textarea>
<p><button id="go">Match against sample jobs</button></p>
<div id="out"></div>
<script>
document.getElementById('go').addEventListener('click', async () => {{
  const resume = document.getElementById('resume').value;
  const res = await fetch('/api/match', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{resume}})
  }});
  const data = await res.json();
  const out = document.getElementById('out');
  if (!res.ok) {{ out.textContent = 'Error: ' + data.error; return; }}
  out.innerHTML = data.results.map((r, i) => `
    <div class="card">
      <h3>${{i + 1}}. ${{r.title}} — ${{r.match_percent}}% (${{r.verdict}})</h3>
      <p class="matched">Matched: ${{r.matched_skills.join(', ') || 'none'}}</p>
      <p class="missing">Missing: ${{r.missing_skills.join(', ') || 'none'}}</p>
    </div>`).join('');
}});
</script>
</body></html>"""


class MatcherHandler(BaseHTTPRequestHandler):
    """GET / (page), GET /api/health, GET /api/sample, POST /api/match."""

    server_version = "ResumeJobMatcher/1.0"

    def log_message(self, *args) -> None:  # keep test/demo output clean
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(200, render_homepage().encode(), "text/html; charset=utf-8")
        elif self.path == "/api/health":
            self._send_json(200, {"status": "ok", "jobs": len(SAMPLE_JOBS)})
        elif self.path == "/api/sample":
            self._send_json(200, {"resume": SAMPLE_RESUME, "jobs": SAMPLE_JOBS})
        else:
            self._send_json(404, {"error": f"no route for {self.path}"})

    def do_POST(self) -> None:
        if self.path != "/api/match":
            self._send_json(404, {"error": f"no route for {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(400, {"error": "missing or oversized request body"})
            return
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": "body is not valid JSON"})
            return
        status, result = handle_match_payload(payload)
        self._send_json(status, result)


def make_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), MatcherHandler)


def serve(host: str, port: int) -> None:
    server = make_server(host, port)
    print(f"Resume-to-Job Matcher at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_jobs(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "jobs" in data:
        data = data["jobs"]
    if not isinstance(data, list):
        raise ValueError("jobs file must contain a JSON list of jobs")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rank job descriptions against a resume (TF-IDF + skills)."
    )
    parser.add_argument("--demo", action="store_true",
                        help="run the built-in synthetic sample (default)")
    parser.add_argument("--resume", metavar="FILE",
                        help="plain-text resume file")
    parser.add_argument("--jobs", metavar="FILE",
                        help="JSON file: list of {title, company, description}")
    parser.add_argument("--json", action="store_true", help="JSON output")
    parser.add_argument("--serve", action="store_true",
                        help="start the web page + /api/match server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.serve:
        serve(args.host, args.port)
        return 0

    if args.resume:
        resume = Path(args.resume).read_text(encoding="utf-8")
        jobs = load_jobs(args.jobs) if args.jobs else SAMPLE_JOBS
    else:
        resume, jobs = SAMPLE_RESUME, SAMPLE_JOBS

    try:
        results = match_resume(resume, jobs)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({
            "resume_skills": sorted(extract_skills(resume)),
            "results": [r.to_dict() for r in results],
        }, indent=2))
    else:
        print(format_report(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
