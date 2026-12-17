import unittest
from model import sample,evaluate
class Test(unittest.TestCase):
    def test_baseline(self):
        r,(a,b),_=evaluate(sample())
        self.assertEqual(len(r),100)
        self.assertLess(a,b)
    def test_contract(self):
        for d in [sample().head(),sample().drop(columns="AQI"),sample().assign(Humidity=101)]:
            with self.assertRaises(ValueError):evaluate(d)
    def test_no_label_leakage(self):
        d=sample()
        p=evaluate(d)[0].Estimated
        d.loc[400:,"AQI"]+=50
        self.assertTrue(p.equals(evaluate(d)[0].Estimated))
