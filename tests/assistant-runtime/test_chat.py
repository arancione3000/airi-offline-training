import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/assistant-runtime'))
import chat


class ChatTests(unittest.TestCase):
    def test_real_batch_cli_answers_from_memory_without_model_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'messages.json'
            path.write_text(json.dumps([{'role':'user','content':'Mi chiamo Áda e vivo a Torino. Come mi chiamo?'}]))
            run=subprocess.run([sys.executable,str(ROOT/'scripts/assistant-runtime/chat.py'),
                                '--messages-file',str(path)],capture_output=True,text=True,check=True,timeout=10)
            value=json.loads(run.stdout)
            self.assertEqual(value['answer'],'Áda')
            self.assertEqual(value['source'],'bounded_context_memory')
            self.assertEqual(run.stderr,'')

    def test_batch_cli_rejects_bad_inputs_before_native_fallback(self):
        cases = [
            (b'{"role":"user","content":"Ciao"}', 'non-empty JSON array'),
            (b'[]', 'non-empty JSON array'),
            (b'[{"role":"user","content":42}]', 'message 1'),
            (b'[{"content":"Ciao"}]', 'message 1'),
            (b'["not a message"]', 'message 1'),
            (b'[{"role":"user","content":', 'invalid JSON at line 1'),
            (bytes([255]), 'UTF-8'),
            (None, 'could not read file'),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for content, diagnostic in cases:
                with self.subTest(diagnostic=diagnostic, content=content):
                    path = Path(directory) / 'messages.json'
                    if content is None:
                        path.unlink(missing_ok=True)
                    else:
                        path.write_bytes(content)
                    run = subprocess.run(
                        [sys.executable, str(ROOT / 'scripts/assistant-runtime/chat.py'),
                         '--messages-file', str(path), '--native-only'],
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(run.returncode, 2)
                    self.assertEqual(run.stdout, '')
                    self.assertIn('--messages-file:', run.stderr)
                    self.assertIn(diagnostic, run.stderr)
                    self.assertNotIn('Traceback', run.stderr)

    def test_batch_and_learning_modes_cannot_be_combined(self):
        with patch.object(sys, 'argv', ['chat.py', '--messages-file', 'messages.json',
                                        '--learn', 'lessons.json']), \
                patch('learn.private_bank') as private_bank, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as failure:
                chat.main()
        self.assertEqual(failure.exception.code, 2)
        private_bank.assert_not_called()

    def test_reset_drops_history_and_does_not_reuse_a_previous_name(self):
        seen=[]
        def native(_self,messages):
            seen.append(list(messages));return 'fallback'
        prompts=iter(['My name is Ada. What is my name?','/reset','What is my name?','/exit'])
        with patch.object(sys,'argv',['chat.py']),patch('builtins.input',side_effect=lambda _:next(prompts)),\
             patch.object(chat.VerifiedNative,'__call__',native),contextlib.redirect_stdout(io.StringIO()):
            chat.main()
        self.assertEqual(len(seen),1)
        self.assertEqual(seen[0],[{'role':'user','content':'What is my name?'}])

    def test_local_checkpoint_requires_hash_bound_approved_record(self):
        with self.assertRaises(ValueError):
            chat.VerifiedNative(cache=Path('unused'),checkpoint=Path('unverified'))


if __name__=='__main__':unittest.main()
