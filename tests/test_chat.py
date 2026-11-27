import unittest
from unittest.mock import patch
from src.ai.chat import system_prompt, reply

class ChatTest(unittest.TestCase):
    def test_humor(self):
        self.assertIn('straightforward',system_prompt(0,lambda:0))
        self.assertIn('playful',system_prompt(100,lambda:0.99))
    @patch('src.ai.chat.request')
    def test_reply(self,request):
        request.return_value={'message':{'content':'Hey!'}}
        self.assertEqual(reply('qwen3.5:4b',[],'hello',35),'Hey!')
        self.assertFalse(request.call_args.args[1]['think'])
    @patch('src.ai.chat.request')
    def test_no_response(self,request):
        request.return_value={'message':{'content':''}}
        with self.assertRaises(RuntimeError): reply('test',[],'hello',35)

if __name__=='__main__': unittest.main()
