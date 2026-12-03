"""Chat with experimental Airi memory and the hash-verified approved native model."""
import argparse
import json
import os
import subprocess
from pathlib import Path
import sys

from assistant import AiriAssistant


class NativeRequestFailed(RuntimeError):
    """Stable user-facing diagnostic for the CLI's approved native route."""


class VerifiedNative:
    """Load once: conversation history and the approved model stay independent."""
    def __init__(self, *, cache, checkpoint=None, record=None):
        if (checkpoint is None) != (record is None):
            raise ValueError('--checkpoint and --model-record must be supplied together')
        self.cache = cache
        self.checkpoint = checkpoint
        self.record = record
        self.runtime = None

    def _load(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'transfer-training'))
        from chat_current import load_current, validate_selected_model

        if self.checkpoint is not None:
            # Validate the approved record and file hashes even on a machine
            # that does not have the optional native inference dependencies.
            root = validate_selected_model(self.checkpoint, self.record)
            from generalist_lm.runtime import GeneralistRuntime
            self.runtime = GeneralistRuntime.from_checkpoint(root)
        else:
            self.runtime, self.record = load_current(self.cache)

    def __call__(self, messages):
        if self.runtime is None:
            try:
                self._load()
            except ImportError as error:
                raise NativeRequestFailed(
                    'native runtime dependencies are unavailable; check PYTHONPATH and Torch'
                ) from error
            except subprocess.SubprocessError as error:
                raise NativeRequestFailed(
                    'approved checkpoint download failed; check GitHub access and try again'
                ) from error
            except FileNotFoundError as error:
                message = ('GitHub CLI (gh) was not found' if error.filename == 'gh'
                           else 'an approved checkpoint file was not found')
                raise NativeRequestFailed(message) from error
            except OSError as error:
                raise NativeRequestFailed('could not read or write approved checkpoint files') from error
            except (ValueError, KeyError, TypeError, RecursionError) as error:
                # The underlying error may contain a private path or response.
                # Stop at the verification gate; never substitute other weights.
                raise NativeRequestFailed(
                    'approved checkpoint rejected: model record, provenance or file integrity check failed'
                ) from error
            except RuntimeError as error:
                raise NativeRequestFailed('approved native runtime could not load the checkpoint') from error
        try:
            answer = self.runtime.chat(messages, temperature=0, max_new_tokens=192)
            if not isinstance(answer, str):
                raise TypeError('native chat must return text')
        except (RuntimeError, ValueError, TypeError, KeyError, OSError) as error:
            raise NativeRequestFailed('approved native runtime could not answer this request') from error
        return answer


def read_batch_messages(path):
    """Read the CLI's JSON conversation without touching native dependencies."""
    try:
        messages = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f'could not read file ({error.strerror})') from error
    except UnicodeError as error:
        raise ValueError('file must be encoded as UTF-8') from error
    except json.JSONDecodeError as error:
        raise ValueError(f'invalid JSON at line {error.lineno}, column {error.colno}') from error
    except RecursionError as error:
        raise ValueError('JSON is nested too deeply') from error
    if not isinstance(messages, list) or not messages:
        raise ValueError('expected a non-empty JSON array of messages')
    for index, message in enumerate(messages, start=1):
        if (not isinstance(message, dict)
                or not isinstance(message.get('role'), str) or not message['role'].strip()
                or not isinstance(message.get('content'), str)):
            raise ValueError(f'message {index} must be an object with a non-empty string role and string content')
    return messages


def main():
    # Avoid CPU oversubscription on ordinary two-core offline runners; explicit
    # user environment settings remain authoritative and Torch is still lazy.
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('airi-current-cache'))
    p.add_argument('--checkpoint', type=Path, help='Local checkpoint parent; requires its approved model record')
    p.add_argument('--model-record', type=Path, help='Hash-bound AIRI_CURRENT.json for the local checkpoint')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--messages-file', type=Path, help='One non-empty JSON array of messages; emit one JSON answer')
    routes_mode = p.add_mutually_exclusive_group()
    routes_mode.add_argument('--native-only', action='store_true',
                             help='Bypass memory and skills for a neural-only measurement')
    routes_mode.add_argument('--no-native', action='store_true',
                             help='Use only local memory and skills; abstain without loading native weights')
    p.add_argument('--skills',type=Path,help='Persistent learned skill bank; default private bank or the bundled qualified bank')
    p.add_argument('--no-skills',action='store_true',help='Disable learned experts while keeping the stable memory/native assistant')
    p.add_argument('--no-paraphrases',action='store_true',help='Keep only exact expert questions and contextual memory')
    mode.add_argument('--learn',type=Path,help='Learn and qualify explicitly trusted labeled lessons, then exit')
    p.add_argument('--procedures', type=Path, help='Open a verified procedural growth snapshot')
    p.add_argument('--procedure-reference', type=Path, help='Independent arithmetic reference manifest')
    p.add_argument('--procedure-reference-sha256', help='Trusted SHA-256 of the reference manifest')
    a = p.parse_args()
    if a.no_native and (a.checkpoint is not None or a.model_record is not None):
        p.error('--no-native does not accept a checkpoint or model record')
    if (a.checkpoint is None) != (a.model_record is None):
        p.error('--checkpoint and --model-record are required together')
    growth = (a.procedures, a.procedure_reference, a.procedure_reference_sha256)
    if any(value is not None for value in growth) and not all(growth):
        p.error('--procedures, --procedure-reference and --procedure-reference-sha256 are required together')
    if a.procedures and (a.native_only or a.no_skills or a.learn):
        p.error('--procedures requires skill routing during chat')
    messages = None
    if a.messages_file is not None:
        try:
            messages = read_batch_messages(a.messages_file)
        except ValueError as error:
            p.error(f'--messages-file: {error}')
    record = None
    if a.model_record is not None:
        try:
            record = json.loads(a.model_record.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise ValueError('expected a JSON object')
        except (OSError, ValueError, RecursionError):
            p.error('--model-record: expected a readable UTF-8 JSON object')
    from learn import LessonFileError, learn_lessons, private_bank, read_lesson_queue, selected_bank
    if a.learn:
        try:
            lessons = read_lesson_queue(a.learn)
        except LessonFileError as error:
            p.error(f'--learn: {error}')
        bank = private_bank(a.skills)
        print(json.dumps({'results': learn_lessons(lessons, bank),
                          'registry': bank.status()}, ensure_ascii=False))
        return
    native = None if a.no_native else VerifiedNative(cache=a.cache, checkpoint=a.checkpoint, record=record)
    bank=None if a.no_skills or a.native_only else selected_bank(a.skills)
    from flexible_skills import default_router
    procedures = None
    if a.procedures:
        from growth_routes import follow_verified_procedures, with_verified_procedures
        try:
            procedures = follow_verified_procedures(*growth)
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
            p.error(f'verified procedures unavailable ({error})')

    def routes(skill_bank):
        router = None if a.no_paraphrases else default_router(skill_bank)
        return router if procedures is None else with_verified_procedures(router, procedures)

    assistant = AiriAssistant(native, skill_bank=bank, query_router=routes(bank))

    def respond(messages):
        if a.native_only:
            return {'answer': native(messages), 'source': 'native_model', 'provenance': None}
        return assistant.respond(messages)

    if messages is not None:
        try:
            result = respond(messages)
        except NativeRequestFailed as error:
            p.exit(1, f'{p.prog}: error: {error}\n')
        print(json.dumps(result, ensure_ascii=False))
        return
    mode_description = ('modello nativo disattivato' if a.no_native
                        else 'memoria, abilità apprese e modello nativo')
    print(f'Airi sperimentale — {mode_description}. /learn FILE, /reset, /exit')
    history = []
    while True:
        try:
            text = input('Tu: ')
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip() in {'/exit', '/quit'}:
            break
        if text.strip() == '/reset':
            history.clear()
            print('Conversazione azzerata.')
            continue
        if text.startswith('/learn '):
            try:
                lessons = read_lesson_queue(Path(text[7:].strip()))
                bank = private_bank(a.skills)
                result = learn_lessons(lessons, bank)
                if not a.no_skills and not a.native_only:
                    assistant.skill_bank=bank
                    assistant.query_router=routes(bank)
                print(json.dumps({'learning':result,'registry':bank.status()},ensure_ascii=False))
            except LessonFileError as error:
                print(f'Lezione rifiutata: {error}.', file=sys.stderr)
            except (ValueError, OSError) as error:
                print(f'Lezione rifiutata ({type(error).__name__}).', file=sys.stderr)
            continue
        if not text.strip():
            continue
        history.append({'role': 'user', 'content': text})
        try:
            result = respond(history)
        except Exception as error:
            # No fabricated answer, no conversation files and no raw API stderr.
            detail = str(error) if isinstance(error, NativeRequestFailed) else type(error).__name__
            print(f'Modello non disponibile ({detail}); la memoria della conversazione resta utilizzabile.', file=sys.stderr)
            continue
        if result.get('component_error'):
            print(result['component_error'], file=sys.stderr)
        if result['source'] == 'abstained':
            print('Airi [nessuna risposta]: la memoria e le abilità disponibili non rispondono a questa domanda.')
            continue
        history.append({'role': 'assistant', 'content': result['answer']})
        label = {'bounded_context_memory':'memoria','learned_skill':'abilità appresa','native_model':'modello',
                 'certified_procedure':'procedura verificata','source_conflict':'chiarimento'}[result['source']]
        print(f"Airi [{label}]: {result['answer']}")


if __name__ == '__main__':
    main()
