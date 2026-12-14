from steering import Steering
from unittest import TestCase,main
class ClientTest(TestCase):
    def setUp(self):
        self.c=Steering()
        self.c.request=lambda url,body: body
    def test_branch(self):
        b=self.c.lora("a.gguf",.1,"shared",[31])
        self.assertEqual(b["mode"],"branch_lora")
        self.assertEqual(b["items"][0]["tag"],"shared")
        self.assertNotIn("max_rel",b)
        self.assertEqual(self.c.apply(**b),b)
    def test_project(self):
        self.assertEqual(self.c.apply([])["max_rel"],.01)
        self.assertEqual(self.c.apply([],max_rel=.03)["max_rel"],.03)
        with self.assertRaises(ValueError):self.c.lora("a","1","invalid")
if __name__=="__main__":main()
