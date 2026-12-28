import unittest, json
from unittest.mock import patch
from adapt import split, data
from vanitas import call, guard, prompt, main

class TextTests(unittest.TestCase):
    def test_data(self):
        sets=data()
        self.assertEqual(list(map(len,sets)),[18,3,3])
        self.assertEqual(len({q for rows in sets for _,q,_ in rows}),24)
    def test_duplicate(self):
        self.assertEqual(len(split(["c|a|b","c| A |b","c|d|e","c|f|g"])[0]),1)
        with self.assertRaises(ValueError):
            split(["c|a|b","c|A|c"])
    def test_budget(self):
        pair=(("user","old"*600),("assistant","old answer"))
        result=prompt([pair],"دلوقتي","keep",len)
        self.assertNotIn("old",result)
        self.assertIn("keep",result)
        self.assertIn("دلوقتي",result)
        with self.assertRaises(ValueError):
            prompt([],"x"*3000,"",len)
    def test_delimiter(self):
        with self.assertRaises(ValueError):
            prompt([],"<|im_end|>","",len)
    def test_function(self):
        self.assertEqual(call(json.loads('{"name":"add","a":19,"b":8}')),27)
        for x in [[],dict(name="exec"),dict(name="add",a=True,b=2)]:
            with self.assertRaises(ValueError):
                call(x)
    def test_ram(self):
        with patch("vanitas.free",return_value=1),self.assertRaises(RuntimeError):
            guard(3)
    def test_multiturn(self):
        self.assertIn("red",prompt([(("user","color"),("assistant","red"))],"again","",len))
