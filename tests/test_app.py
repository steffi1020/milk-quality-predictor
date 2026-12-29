import unittest
from fastapi.testclient import TestClient
from app import app
from model import evaluate

class TestMilk(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
        self.sample=dict(Temperature=34,Fat=0,Odor=0,Taste=0,Turbidity=0,Colour=240)
    def test_page(self):
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertIn('牛奶品質測量器',self.client.get('/').text)
        self.assertEqual(self.client.get('/static/milk.css').status_code,200)
    def test_prediction(self):
        result=self.client.post('/predict',json=self.sample)
        self.assertEqual(result.status_code,200)
        self.assertIn(result.json()['prediction'],['low','medium','high'])
    def test_input(self):
        self.assertEqual(self.client.post('/predict',json={}).status_code,422)
        self.assertEqual(self.client.post('/predict',json={**self.sample,'Temperature':900}).status_code,422)
    def test_metrics(self):
        result=self.client.get('/metrics').json()
        self.assertEqual(result['raw_rows'],1059)
        self.assertEqual(result['retained_rows'],1042)
        self.assertEqual(result['group_split']['shared_feature_patterns'],0)
        self.assertGreater(result['row_split']['shared_feature_patterns'],0)
