"""Tests for resume_job_matcher.py — stdlib unittest, no network.

The web tests bind an ephemeral localhost port (port 0) and talk to
the server in-process; nothing leaves the machine.
"""

import contextlib
import io
import json
import math
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import resume_job_matcher as m

HERE = Path(__file__).parent


class TestTokenizeAndTfidf(unittest.TestCase):
    def test_tokenize_lowercases_and_drops_stopwords(self):
        self.assertEqual(
            m.tokenize("The Python and the SQL"), ["python", "sql"]
        )

    def test_tokenize_keeps_cpp_and_csharp(self):
        self.assertEqual(m.tokenize("C++ and C#"), ["c++", "c#"])

    def test_tokenize_empty(self):
        self.assertEqual(m.tokenize(""), [])
        self.assertEqual(m.tokenize("the and of"), [])

    def test_terms_include_bigrams(self):
        self.assertIn("machine learning", m.terms("machine learning models"))

    def test_idf_rare_term_beats_common_term(self):
        docs = ["python sql", "python flask", "python docker"]
        idf = m.compute_idf(docs)
        self.assertGreater(idf["flask"], idf["python"])

    def test_idf_smoothing_floor(self):
        idf = m.compute_idf(["python", "python"])
        self.assertAlmostEqual(idf["python"], 1.0)  # in every doc -> floor

    def test_tfidf_vector_is_unit_length(self):
        idf = m.compute_idf(["python sql pandas", "python flask"])
        vec = m.tfidf_vector("python sql pandas", idf)
        self.assertAlmostEqual(
            math.sqrt(sum(v * v for v in vec.values())), 1.0, places=9
        )

    def test_tfidf_vector_empty_text(self):
        self.assertEqual(m.tfidf_vector("", {"python": 1.0}), {})

    def test_cosine_identical_is_one(self):
        idf = m.compute_idf(["python sql", "flask docker"])
        vec = m.tfidf_vector("python sql", idf)
        self.assertAlmostEqual(m.cosine_similarity(vec, vec), 1.0, places=9)

    def test_cosine_disjoint_is_zero(self):
        idf = m.compute_idf(["python sql", "flask docker"])
        a = m.tfidf_vector("python sql", idf)
        b = m.tfidf_vector("flask docker", idf)
        self.assertEqual(m.cosine_similarity(a, b), 0.0)

    def test_cosine_empty_vector_is_zero(self):
        self.assertEqual(m.cosine_similarity({}, {"python": 1.0}), 0.0)

    def test_cosine_never_exceeds_one(self):
        # Float rounding must not produce 1.0000000002 (Day 18 bug).
        vec = {"a": 0.6, "b": 0.8}
        self.assertLessEqual(m.cosine_similarity(vec, vec), 1.0)

    def test_top_shared_terms_orders_by_contribution(self):
        a = {"python": 0.9, "sql": 0.1}
        b = {"python": 0.9, "sql": 0.5}
        self.assertEqual(m.top_shared_terms(a, b), ["python", "sql"])


class TestSkillExtraction(unittest.TestCase):
    def test_basic_skills(self):
        self.assertEqual(
            m.extract_skills("Python, SQL and Docker"),
            {"python", "sql", "docker"},
        )

    def test_aliases_resolve_to_canonical(self):
        skills = m.extract_skills("ML with sklearn and NLP")
        self.assertEqual(
            skills,
            {"machine learning", "scikit-learn", "natural language processing"},
        )

    def test_javascript_is_not_java(self):
        self.assertEqual(m.extract_skills("JavaScript developer"), {"javascript"})

    def test_mysql_is_not_sql(self):
        self.assertEqual(m.extract_skills("MySQL admin"), {"mysql"})

    def test_hyphenated_phrase_matches(self):
        self.assertIn("machine learning", m.extract_skills("machine-learning"))

    def test_node_js_and_cpp(self):
        self.assertEqual(
            m.extract_skills("Node.js services, some C++"),
            {"node.js", "c++"},
        )

    def test_ci_cd_matches(self):
        self.assertIn("ci/cd", m.extract_skills("owns CI/CD pipelines"))

    def test_case_insensitive_and_sentence_end(self):
        self.assertEqual(m.extract_skills("I know PYTHON."), {"python"})

    def test_empty_text_no_skills(self):
        self.assertEqual(m.extract_skills(""), set())

    def test_vocabulary_size(self):
        self.assertGreaterEqual(len(m.SKILLS), 60)


class TestMatching(unittest.TestCase):
    def setUp(self):
        self.results = m.match_resume(m.SAMPLE_RESUME, m.SAMPLE_JOBS)

    def test_sample_has_five_ranked_jobs(self):
        self.assertEqual(len(self.results), 5)
        percents = [r.match_percent for r in self.results]
        self.assertEqual(percents, sorted(percents, reverse=True))

    def test_ml_job_ranks_first_frontend_last(self):
        self.assertEqual(self.results[0].title, "Machine Learning Engineer")
        self.assertEqual(self.results[-1].title, "Frontend Developer")

    def test_top_job_missing_skills(self):
        self.assertEqual(
            self.results[0].missing_skills, ["pytorch", "tensorflow"]
        )
        self.assertIn("python", self.results[0].matched_skills)

    def test_match_percent_within_bounds(self):
        for r in self.results:
            self.assertGreaterEqual(r.match_percent, 0.0)
            self.assertLessEqual(r.match_percent, 100.0)
            self.assertGreaterEqual(r.tfidf_cosine, 0.0)
            self.assertLessEqual(r.tfidf_cosine, 1.0)

    def test_title_counts_as_signal(self):
        # "Python" appears only in the title, not the description.
        jobs = [{"title": "Python Developer",
                 "description": "Build services and write tests."}]
        [r] = m.match_resume("Python developer", jobs)
        self.assertIn("python", r.matched_skills)

    def test_job_with_no_known_skills_has_zero_coverage(self):
        jobs = [{"title": "Poet", "description": "Write verses about moons."}]
        [r] = m.match_resume(m.SAMPLE_RESUME, jobs)
        self.assertEqual(r.skill_coverage, 0.0)
        self.assertEqual(r.missing_skills, [])

    def test_empty_resume_rejected(self):
        with self.assertRaises(ValueError):
            m.match_resume("   ", m.SAMPLE_JOBS)

    def test_empty_job_list_rejected(self):
        with self.assertRaises(ValueError):
            m.match_resume(m.SAMPLE_RESUME, [])

    def test_job_without_description_rejected(self):
        with self.assertRaises(ValueError):
            m.match_resume(m.SAMPLE_RESUME, [{"title": "X", "description": " "}])

    def test_too_many_jobs_rejected(self):
        jobs = [{"title": f"J{i}", "description": "python"} for i in range(51)]
        with self.assertRaises(ValueError):
            m.match_resume(m.SAMPLE_RESUME, jobs)

    def test_deterministic_tie_break_by_title(self):
        jobs = [
            {"title": "Zeta", "description": "python sql"},
            {"title": "Alpha", "description": "python sql"},
        ]
        results = m.match_resume("python sql", jobs)
        self.assertEqual([r.title for r in results], ["Alpha", "Zeta"])

    def test_verdict_thresholds(self):
        self.assertEqual(m.verdict_for(60), "Strong match")
        self.assertEqual(m.verdict_for(59.9), "Moderate match")
        self.assertEqual(m.verdict_for(40), "Moderate match")
        self.assertEqual(m.verdict_for(20), "Weak match")
        self.assertEqual(m.verdict_for(19.9), "Poor match")

    def test_result_is_json_serializable(self):
        payload = json.dumps([r.to_dict() for r in self.results])
        self.assertIn("Machine Learning Engineer", payload)

    def test_report_mentions_ranking_and_missing(self):
        report = m.format_report(self.results)
        self.assertIn("1. Machine Learning Engineer", report)
        self.assertIn("Missing: pytorch, tensorflow", report)

    def test_sample_files_match_built_ins(self):
        resume = (HERE / "sample_resume.txt").read_text(encoding="utf-8")
        jobs = m.load_jobs(str(HERE / "sample_jobs.json"))
        self.assertEqual(resume, m.SAMPLE_RESUME)
        self.assertEqual(jobs, m.SAMPLE_JOBS)
        self.assertEqual(
            m.match_resume(resume, jobs)[0].title, "Machine Learning Engineer"
        )


class TestPayloadLogic(unittest.TestCase):
    def test_valid_payload_defaults_to_sample_jobs(self):
        status, body = m.handle_match_payload({"resume": m.SAMPLE_RESUME})
        self.assertEqual(status, 200)
        self.assertEqual(len(body["results"]), 5)
        self.assertIn("python", body["resume_skills"])

    def test_custom_jobs_payload(self):
        status, body = m.handle_match_payload({
            "resume": "python sql docker",
            "jobs": [{"title": "Dev", "description": "python sql"}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["results"][0]["missing_skills"], [])

    def test_missing_resume_is_400(self):
        status, body = m.handle_match_payload({"jobs": []})
        self.assertEqual(status, 400)
        self.assertIn("resume", body["error"])

    def test_non_object_payload_is_400(self):
        status, _ = m.handle_match_payload(["not", "a", "dict"])
        self.assertEqual(status, 400)

    def test_jobs_not_a_list_is_400(self):
        status, _ = m.handle_match_payload(
            {"resume": "python", "jobs": "nope"}
        )
        self.assertEqual(status, 400)

    def test_homepage_has_form_and_api_call(self):
        page = m.render_homepage()
        self.assertIn("Resume-to-Job Matcher", page)
        self.assertIn("/api/match", page)
        self.assertIn("<textarea", page)

    def test_homepage_escapes_resume_html(self):
        page = m.render_homepage("<script>alert(1)</script>")
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertIn("&lt;script&gt;", page)


class TestWebServer(unittest.TestCase):
    """Real HTTP against an ephemeral localhost port — no external network."""

    @classmethod
    def setUpClass(cls):
        cls.server = m.make_server("127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, path):
        with urllib.request.urlopen(
            f"http://127.0.0.1:{self.port}{path}", timeout=5
        ) as resp:
            return resp.status, resp.read().decode()

    def test_get_homepage(self):
        status, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("Resume-to-Job Matcher", body)

    def test_get_health(self):
        status, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")

    def test_get_sample(self):
        status, body = self._get("/api/sample")
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(len(data["jobs"]), 5)

    def test_unknown_route_is_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/nope")
        self.assertEqual(ctx.exception.code, 404)

    def test_post_match(self):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/match",
            data=json.dumps({"resume": m.SAMPLE_RESUME}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as resp:
            data = json.loads(resp.read().decode())
        self.assertEqual(resp.status, 200)
        self.assertEqual(data["results"][0]["title"], "Machine Learning Engineer")

    def test_post_invalid_json_is_400(self):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/match",
            data=b"{not json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(request, timeout=5)
        self.assertEqual(ctx.exception.code, 400)


class TestCli(unittest.TestCase):
    def test_demo_mode(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = m.main(["--demo"])
        self.assertEqual(code, 0)
        self.assertIn("Machine Learning Engineer", out.getvalue())

    def test_demo_json_mode(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = m.main(["--demo", "--json"])
        data = json.loads(out.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(len(data["results"]), 5)

    def test_file_mode(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = m.main([
                "--resume", str(HERE / "sample_resume.txt"),
                "--jobs", str(HERE / "sample_jobs.json"),
            ])
        self.assertEqual(code, 0)
        self.assertIn("59.7%", out.getvalue())


if __name__ == "__main__":
    unittest.main()
