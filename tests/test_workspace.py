import unittest,json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workspace import prepare_series, read_user_csv, forecast_local, run_method, point_metrics, SeriesError
from copilot import complete, parse_forecast, forecast_messages, CopilotError, list_models

class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.df=pd.DataFrame({"jour":pd.date_range("2025-01-01",periods=200,freq="D"),"ventes":50+np.sin(np.arange(200)*2*np.pi/7)})
        self.series,self.freq=prepare_series(self.df,"jour","ventes")
    def test_csv_mapping_and_frequency(self):
        d=read_user_csv(self.df.to_csv(index=False,sep=";").encode())
        s,f=prepare_series(d,"jour","ventes")
        self.assertEqual(len(s),200)
        self.assertEqual(f.freqstr,"D")
        with self.assertRaises(SeriesError): prepare_series(d.drop(index=10),"jour","ventes")
    def test_all_local_methods(self):
        for m in ["Seasonal Naive","Holt (tendance)","AR Ridge"]:
            result,test,score=run_method(self.series,self.freq,14,7,lambda y:(forecast_local(y,14,7,m),None,None))
            self.assertEqual(len(result),14); self.assertEqual(len(test),14)
            self.assertEqual(result.timestamp.iloc[0],self.series.timestamp.iloc[-1]+pd.Timedelta(days=1))
            self.assertTrue(np.isfinite(result.forecast).all())
            self.assertIn("MASE",score)
    def test_holdout_not_passed(self):
        lengths=[]
        def predict(y): lengths.append(len(y)); return np.repeat(y[-1],14),None,None
        run_method(self.series,self.freq,14,7,predict)
        self.assertEqual(lengths,[186,200])
    def test_mase_constant(self):
        self.assertTrue(np.isnan(point_metrics(np.ones(40),np.ones(3),np.ones(3),7)["MASE"]))
    def test_forecast_parser(self):
        self.assertEqual(parse_forecast('{"forecasts":[1,2,3]}',3),[1,2,3])
        for invalid in ['{"forecasts":[1]}','{"forecasts":[true,2,3]}','{"forecasts":[NaN,2,3]}','fake']:
            with self.assertRaises(CopilotError): parse_forecast(invalid,3)
        self.assertIn('"frequency": "D"',forecast_messages(list(range(24)),3,"D")[1]["content"])
    def test_api_client_mocked(self):
        with patch("copilot._request",return_value={"choices":[{"message":{"content":"OK"},"finish_reason":"stop"}],"model":"test","usage":{"total_tokens":20}}):
            text,meta=complete("not-real-key","model",[])
            self.assertEqual(text,"OK"); self.assertEqual(meta["usage"]["total_tokens"],20)
        with patch("copilot._request",return_value={"data":[{"id":"text-model"},{"id":"whisper"}]}):
            self.assertEqual(list_models("not-real-key"),["text-model"])
if __name__=="__main__": unittest.main()

class GeminiTests(unittest.TestCase):
    def test_gemini_response(self):
        from copilot import provider_complete
        with patch("copilot._gemini_request",return_value={"candidates":[{"content":{"parts":[{"text":"thinking","thought":True},{"text":"OK"}]},"finishReason":"STOP"}],"usageMetadata":{"totalTokenCount":12}}) as mocked:
            ans,meta=provider_complete("Gemini","not-real-key","gemini-3.5-flash-lite",[{"role":"system","content":"System"},{"role":"user","content":"test"}])
            self.assertEqual(ans,"OK")
            self.assertEqual(meta["usage"]["total_tokens"],12)
            self.assertIn(":generateContent",mocked.call_args.args[1])
            self.assertEqual(mocked.call_args.args[2]["contents"][0]["role"],"user")
    def test_gemini_models(self):
        from copilot import provider_models
        with patch("copilot._gemini_request",return_value={"models":[{"name":"models/gemini-3.5-flash-lite","supportedGenerationMethods":["generateContent"]},{"name":"models/gemini-embedding-001","supportedGenerationMethods":["embedContent"]}]}):
            self.assertEqual(provider_models("Gemini","fake-key"),["gemini-3.5-flash-lite"])
