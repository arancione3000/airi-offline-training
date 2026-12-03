import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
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

    def test_no_native_batch_abstains_without_constructing_the_native_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'messages.json'
            path.write_text('[{"role":"user","content":"Ciao. Come stai?"}]', encoding='utf-8')
            output = io.StringIO()
            with patch.object(sys, 'argv', ['chat.py', '--messages-file', str(path),
                                            '--no-native', '--no-skills']), \
                    patch.object(chat, 'VerifiedNative') as native, contextlib.redirect_stdout(output):
                chat.main()
            native.assert_not_called()
            self.assertEqual(json.loads(output.getvalue()),
                             {'answer': None, 'source': 'abstained', 'provenance': None})

    def test_real_no_native_cli_preserves_memory_and_bundled_skills(self):
        prompts = [
            ([{'role': 'user', 'content': 'Mi chiamo Áda. Come mi chiamo?'}],
             'Áda', 'bounded_context_memory'),
            ([{'role': 'user', 'content': 'Il segnale acquisito è Abé42.'},
              {'role': 'user', 'content': 'Come restituisci il segnale?'}], '24ébA', 'learned_skill'),
            ([{'role': 'user', 'content': 'Ciao. Come stai?'}], None, 'abstained'),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'messages.json'
            command = [sys.executable, str(ROOT / 'scripts/assistant-runtime/chat.py'), '--no-native']
            for messages, answer, source in prompts:
                with self.subTest(source=source):
                    path.write_text(json.dumps(messages), encoding='utf-8')
                    run = subprocess.run(command + ['--messages-file', str(path)],
                                         env={**os.environ, 'HOME': directory}, capture_output=True,
                                         text=True, check=True, timeout=10)
                    result = json.loads(run.stdout)
                    self.assertEqual((result['answer'], result['source']), (answer, source))
                    self.assertEqual(run.stderr, '')
            run = subprocess.run(command + ['--no-skills'],
                                 input='Ciao. Come stai?\nMi chiamo Áda. Come mi chiamo?\n/exit\n',
                                 env={**os.environ, 'HOME': directory}, capture_output=True,
                                 text=True, check=True, timeout=10)
            self.assertIn('Airi [nessuna risposta]', run.stdout)
            self.assertIn('Airi [memoria]: Áda', run.stdout)
            self.assertEqual(run.stderr, '')

    def test_no_native_conflicts_are_configuration_errors(self):
        for other in (['--native-only'], ['--checkpoint', '/not-used', '--model-record', '/not-used']):
            with self.subTest(other=other), \
                    patch.object(sys, 'argv', ['chat.py', '--no-native', *other]), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as failure:
                    chat.main()
                self.assertEqual(failure.exception.code, 2)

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

    def test_valid_batch_without_native_dependency_returns_no_json_answer(self):
        for failure, diagnostic in [
            (ModuleNotFoundError('private import detail'), 'native runtime dependencies are unavailable'),
            (subprocess.CalledProcessError(1, ['gh'], stderr='private gh diagnostics'),
             'approved checkpoint download failed'),
            (FileNotFoundError(2, 'missing private file', '/home/private/checkpoint'),
             'an approved checkpoint file was not found'),
        ]:
            with self.subTest(diagnostic=diagnostic), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'messages.json'
                path.write_text('[{"role":"user","content":"Ciao!"}]', encoding='utf-8')
                out, err = io.StringIO(), io.StringIO()
                with patch.object(sys, 'argv', ['chat.py', '--messages-file', str(path), '--no-skills']), \
                        patch.object(chat.VerifiedNative, '_load', side_effect=failure) as load, \
                        contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    with self.assertRaises(SystemExit) as result:
                        chat.main()
                load.assert_called_once_with()
                self.assertEqual(result.exception.code, 1)
                self.assertEqual(out.getvalue(), '')
                self.assertIn(diagnostic, err.getvalue())
                self.assertNotIn('private', err.getvalue())
                self.assertNotIn('Traceback', err.getvalue())

    def test_valid_batch_with_verified_native_output_remains_single_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'messages.json'
            path.write_text('[{"role":"user","content":"Ciao!"}]', encoding='utf-8')
            out, err = io.StringIO(), io.StringIO()
            def load(native):
                native.runtime = SimpleNamespace(chat=lambda *args, **kwargs: 'Risposta nativa')
            with patch.object(sys, 'argv', ['chat.py', '--messages-file', str(path), '--native-only']), \
                    patch.object(chat.VerifiedNative, '_load', load), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                chat.main()
            self.assertEqual(json.loads(out.getvalue()),
                             {'answer': 'Risposta nativa', 'source': 'native_model', 'provenance': None})
            self.assertEqual(err.getvalue(), '')

    def test_real_batch_cli_rejects_tampered_checkpoint_before_importing_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            messages = root / 'messages.json'
            messages.write_text('[{"role":"user","content":"Ciao!"}]', encoding='utf-8')
            (root / 'model').mkdir()
            (root / 'model/model.pt').write_bytes(b'tampered weights')
            digest = '0' * 64
            record = root / 'AIRI_CURRENT.json'
            record.write_text(json.dumps({
                'schema': 1, 'model_id': 'airi-native', 'scope': 'verified offline champion',
                'production_qualified': False, 'live_promoted': False, 'revision': 1,
                'completed_steps': 1, 'checkpoint_release': 'airi-offline-test',
                'weights_digest': digest, 'fingerprint': digest, 'parent_weights_digest': None,
                'model_file_sha256': digest, 'model_files': {'model/model.pt': digest},
            }), encoding='utf-8')
            run = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/assistant-runtime/chat.py'),
                 '--messages-file', str(messages), '--native-only', '--checkpoint', str(root),
                 '--model-record', str(record)], capture_output=True, text=True, timeout=10)
            self.assertEqual(run.returncode, 1)
            self.assertEqual(run.stdout, '')
            self.assertIn('file integrity check failed', run.stderr)
            self.assertNotIn(str(root), run.stderr)
            self.assertNotIn('Traceback', run.stderr)

    def test_current_checkpoint_downloader_captures_cli_output(self):
        transfer = str(ROOT / 'scripts/transfer-training')
        with patch.object(sys, 'path', [transfer, *sys.path]):
            import chat_current

        weights = b'fixture weights only'
        archive_bytes = b'fixture archive only'
        sha = lambda data: hashlib.sha256(data).hexdigest()
        record = {
            'schema': 1, 'model_id': 'airi-native', 'scope': 'verified offline champion',
            'production_qualified': False, 'live_promoted': False, 'revision': 1,
            'completed_steps': 1, 'checkpoint_release': 'airi-offline-test',
            'weights_digest': sha(weights), 'fingerprint': 'f' * 64, 'parent_weights_digest': None,
            'model_file_sha256': sha(weights), 'model_files': {'model/model.pt': sha(weights)},
        }
        archive_name = 'AIRI_TRAINING_00001_MODEL.zip'
        index = {
            'fingerprint': record['fingerprint'], 'completed_steps': 1,
            'production_qualified': False, 'live_promoted': False,
            'archives': [{'name': archive_name, 'bytes': len(archive_bytes), 'sha256': sha(archive_bytes)}],
        }

        def download(command, **options):
            directory = Path(command[command.index('--dir') + 1])
            pattern = command[command.index('--pattern') + 1]
            data = archive_bytes if pattern == archive_name else json.dumps(index).encode()
            (directory / pattern).write_bytes(data)

        def extract(_archive, directory):
            target = directory / 'checkpoint/model/model.pt'
            target.parent.mkdir(parents=True)
            target.write_bytes(weights)

        fake_runtime = object()
        modules = {
            'generalist_lm': SimpleNamespace(),
            'generalist_lm.runtime': SimpleNamespace(
                GeneralistRuntime=SimpleNamespace(from_checkpoint=lambda _path: fake_runtime)),
            'session': SimpleNamespace(sha256_file=lambda path: sha(path.read_bytes()),
                                       atomic_json=lambda path, value: path.write_text(json.dumps(value))),
            'transport': SimpleNamespace(safe_extract=extract),
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules), \
                patch.object(chat_current.subprocess, 'run', side_effect=download) as run:
            self.assertEqual(chat_current.load_current(directory, record), (fake_runtime, record))
        self.assertEqual(run.call_count, 2)
        self.assertTrue(all(call.kwargs.get('capture_output') for call in run.call_args_list))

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
