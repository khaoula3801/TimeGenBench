import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest
from server_ai import server_config
from pro_dashboard import demo_series
from workspace import prepare_series

class ProTests(unittest.TestCase):
    def test_demo_reproducible(self):
        a=demo_series()
        self.assertTrue(a.equals(demo_series()))
        self.assertEqual(len(prepare_series(a,"timestamp","target")[0]),480)
    def test_secret_provider(self):
        with patch.dict(os.environ, {"AI_PROVIDER":"Groq","GROQ_API_KEY":"test-only","AI_MODEL":"test-model"}):
            self.assertEqual(server_config(),("Groq","test-only","test-model"))
        with patch.dict(os.environ, {"AI_PROVIDER":"Gemini","GEMINI_API_KEY":"test-only","AI_MODEL":"test-model"}):
            self.assertEqual(server_config(),("Gemini","test-only","test-model"))
        with patch.dict(os.environ, {"AI_PROVIDER":"Groq","GROQ_API_KEY":"COLLE_VOTRE_CLE_ICI"}):
            self.assertEqual(server_config()[1],"")
    def test_studio_workflow(self):
        with patch.dict(os.environ,{"AI_PROVIDER":"Groq","GROQ_API_KEY":""}):
            a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=30).run()
            self.assertFalse(a.exception)
            self.assertEqual(len(a.session_state["work_result"][1]),3)
            self.assertFalse(any("clé" in x.label.lower() for x in a.text_input))
            a.radio(key="pro_chart_mode").set_value("Test historique").run()
            self.assertFalse(a.exception)
            a.number_input(key="pro_horizon").set_value(48).run()
            self.assertFalse(a.exception)
            a.button(key="pro_run").click().run()
            self.assertFalse(a.exception)
            self.assertEqual(a.session_state["work_result"][0][1],48)
            a.button(key="tg3_nav_copilot").click().run()
            self.assertFalse(a.exception)
            self.assertFalse(any("clé" in x.label.lower() for x in a.text_input))
            a.button(key="tg3_nav_home").click().run()
            self.assertFalse(a.exception)
    def test_copilot_mocked_server_key(self):
        with patch.dict(os.environ,{"AI_PROVIDER":"Groq","GROQ_API_KEY":"fake-test-secret","AI_MODEL":"test-model"}):
            with patch("server_ai.request_completion",return_value=("AR Ridge : réponse simulée de test.",{"model":"test-model"})) as mock:
                a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=30).run()
                self.assertFalse(a.exception)
                self.assertFalse(mock.called)
                a.checkbox(key="pro_chat_consent").check().run()
                a.button(key="pro_suggest_Quel modèle choisir ?").click().run()
                self.assertFalse(a.exception)
                self.assertEqual(len(a.session_state["pro_chat"]),2)
                self.assertEqual(mock.call_count,1)
                self.assertFalse(any("fake-test-secret" in str(x.value) for x in a.markdown))

    def test_direct_navigation(self):
        with patch.dict(os.environ,{"AI_PROVIDER":"Groq","GROQ_API_KEY":""}):
            a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=30).run()
            for slug in ("home","data","forecast","benchmark","learning","llm","covariates","audit","copilot","studio"):
                a.button(key="tg3_nav_"+slug).click().run()
                self.assertFalse(a.exception,slug)
            a.button(key="tg3_nav_home").click().run()
            self.assertEqual(a.session_state["tg_page"],"Accueil")
            a.button(key="go_benchmark").click().run()
            self.assertEqual(a.session_state["tg_page"],"Benchmark")
