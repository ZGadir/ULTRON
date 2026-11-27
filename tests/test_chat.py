import unittest
from unittest.mock import patch
from src.ai.chat import system_prompt, reply

class ChatTest(unittest.TestCase):
    def test_humor(self):
        # Verify that the humour slider selects the correct
        # personality instructions at different percentages.
        self.assertIn(
            'without forcing jokes',
            system_prompt(0, lambda: 0)
        )
        self.assertIn(
            'friendly roasting',
            system_prompt(100, lambda: 0.99)
        )
        # Verify both possible behaviours at 50% humour.
        self.assertIn(
            'friendly roasting',
            system_prompt(50, lambda: 0.25)
        )
        self.assertIn(
            'without forcing jokes',
            system_prompt(50, lambda: 0.75)
        )

    def test_stage_directions(self):
        # Ensure roleplay directions are removed before
        # responses are displayed or spoken aloud.
        from src.ai.chat import clean_response

        self.assertEqual(
            clean_response("(A brief pause)\nHello there."),
            "Hello there."
        )
        self.assertEqual(
            clean_response("*Chuckles*\nNice try."),
            "Nice try."
        )
        # Preserve parentheses used in normal conversation.
        self.assertEqual(
            clean_response("That's funny (and true)."),
            "That's funny (and true)."
        )

    @patch('src.ai.chat.request')
    # Check the returned reply and the outgoing thinking option with a mocked API.
    # The mock verifies the chat request and response handling without a running Ollama instance.
    def test_reply(self,request):
        request.return_value={'message':{'content':'Hey!'}}
        self.assertEqual(reply('qwen3.5:4b',[],'hello',35),'Hey!')
        self.assertFalse(request.call_args.args[1]['think'])
    @patch('src.ai.chat.request')
    # Verify that an empty model reply raises an error.
    # This guards against treating a blank response as a successful chat turn.
    def test_no_response(self,request):
        request.return_value={'message':{'content':''}}
        with self.assertRaises(RuntimeError): reply('test',[],'hello',35)

if __name__=='__main__': unittest.main()
