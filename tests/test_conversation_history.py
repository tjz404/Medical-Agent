"""Exercise production HTTP handlers without loading external medical models."""

import ast
import json
import tempfile
import threading
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

from fastapi import Cookie, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from conversation_store import ConversationStore
from i18n import LOCALE_COOKIE, resolve_locale


ROOT = Path(__file__).resolve().parents[1]


def make_app(store):
    app = FastAPI()
    app.mount('/static', StaticFiles(directory=ROOT / 'static'))

    async def stream(query, **kwargs):
        yield {"type": "response", "content": f"Reply: {query}", "agent": "CONVERSATION_AGENT"}

    class QueryRequest(BaseModel):
        query: str

    namespace = {
        "app": app, "Optional": Optional, "Cookie": Cookie, "BaseModel": BaseModel,
        "Request": Request, "Response": Response, "HTMLResponse": HTMLResponse,
        "StreamingResponse": StreamingResponse, "HTTPException": HTTPException,
        "uuid": uuid, "json": json, "conversation_store": store,
        "LOCALE_COOKIE": LOCALE_COOKIE, "resolve_locale": resolve_locale,
        "templates": Jinja2Templates(directory=ROOT / 'templates'),
        "config": SimpleNamespace(api=SimpleNamespace(max_speech_text_length=10000)),
        "ensure_model_credentials": lambda: None, "process_query_streaming": stream,
        "forget_conversation": Mock(), "pending_validations": {}, "pending_validations_lock": threading.Lock(),
        "QueryRequest": QueryRequest,
        "process_query": lambda query, **kwargs: {"messages": [AIMessage(content=f'Reply: {query}')], "agent_name": 'CONVERSATION_AGENT'},
        "remember_pending_validation": lambda *args: None,
    }
    names = {
        "set_session_cookie", "delete_session_cookie", "set_history_cookie", "request_locale",
        "set_locale_cookie", "index", "clear_conversation", "list_conversations",
        "open_conversation", "delete_conversation", "chat_stream", "chat",
        "ConversationTitleRequest", "create_conversation", "rename_conversation", "export_conversation",
    }
    tree = ast.parse((ROOT / 'app.py').read_text())
    nodes = [node for node in tree.body if getattr(node, 'name', None) in names]
    exec(compile(ast.Module(nodes, type_ignores=[]), 'app.py', 'exec'), namespace)
    return app, namespace


class ConversationHistoryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'history.sqlite3'
        self.store = ConversationStore(self.path)
        self.app, self.namespace = make_app(self.store)
        self.client = TestClient(self.app, base_url='https://testserver')
        self.addCleanup(self.client.close)

    def send(self, text='Private medical question'):
        response = self.client.get('/chat-stream', params={'query': text})
        self.assertEqual(response.status_code, 200)
        self.assertIn('"type": "done"', response.text)
        return self.client.cookies.get('session_id')

    def test_stream_sets_private_persistent_cookies_and_refresh_preserves_history(self):
        first = self.send()
        owner = self.client.cookies.get('history_id')
        response = self.client.get('/')
        self.assertNotIn('session_id=', response.headers.get('set-cookie', ''))
        self.assertEqual(self.client.cookies.get('session_id'), first)
        self.assertEqual(self.client.cookies.get('history_id'), owner)
        self.send('Follow-up')
        self.assertEqual(self.client.cookies.get('session_id'), first)
        self.assertEqual(len(self.store.messages(first)), 4)
        history = self.client.get('/conversations').json()
        self.assertEqual(history['active_id'], first)
        self.assertEqual(len(history['conversations']), 1)
        for cookie in self.client.cookies.jar:
            self.assertTrue(cookie.secure)
            if cookie.name != LOCALE_COOKIE:
                self.assertIn('HttpOnly', cookie._rest)
            self.assertIsNotNone(cookie.expires)

    def test_new_conversation_preserves_old_and_old_can_be_continued(self):
        first = self.send()
        self.assertEqual(self.client.post('/conversation/clear').status_code, 204)
        self.assertIsNone(self.client.cookies.get('session_id'))
        second = self.send('Another question')
        self.assertNotEqual(first, second)
        self.assertEqual(len(self.client.get('/conversations').json()['conversations']), 2)
        opened = self.client.post(f'/conversations/{first}/open')
        self.assertEqual(opened.status_code, 200)
        self.assertEqual(opened.json()['messages'][0]['content'], 'Private medical question')
        self.send('Continue old conversation')
        self.assertEqual(len(self.store.messages(first)), 4)
        self.assertEqual(len(self.store.messages(second)), 2)

    def test_other_browser_cannot_read_delete_or_inject_into_a_conversation(self):
        first = self.send()
        with TestClient(self.app, base_url='https://testserver') as other:
            self.assertEqual(other.get('/conversations').json()['conversations'], [])
            self.assertEqual(other.post(f'/conversations/{first}/open').status_code, 404)
            self.assertEqual(other.delete(f'/conversations/{first}').status_code, 404)
            other.cookies.set('session_id', first, domain='testserver.local', path='/')
            other.get('/chat-stream', params={'query': 'Not the owner'})
            self.assertNotEqual(other.cookies.get('session_id'), first)
            self.assertEqual(len(self.store.messages(first)), 2)

    def test_delete_removes_messages_and_detaches_active_conversation(self):
        first = self.send()
        self.namespace['pending_validations']['review'] = {'session_id': first}
        self.assertEqual(self.client.delete(f'/conversations/{first}').status_code, 204)
        self.namespace['forget_conversation'].assert_called_once_with(first)
        self.assertEqual(self.namespace['pending_validations'], {})
        self.assertIsNone(self.client.cookies.get('session_id'))
        self.assertEqual(self.store.messages(first), [])
        self.assertEqual(self.client.post(f'/conversations/{first}/open').status_code, 404)
        self.store.add_reply(first, 'Late reply', 'CONVERSATION_AGENT')
        self.assertEqual(self.store.messages(first), [])

    def test_database_survives_reopening_and_is_not_public(self):
        first = self.send()
        reopened = ConversationStore(self.path)
        self.assertEqual(len(reopened.messages(first)), 2)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.client.get('/private/conversations.sqlite3').status_code, 404)
        self.assertIn('private/', (ROOT / '.gitignore').read_text())
        self.assertIn('private/', (ROOT / '.dockerignore').read_text())

    def test_nonstreaming_chat_uses_the_same_persistent_conversation(self):
        first = self.send()
        response = self.client.post('/chat', json={'query': 'Nonstreamed follow-up'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.cookies.get('session_id'), first)
        self.assertEqual(self.store.messages(first)[-1]['content'], 'Reply: Nonstreamed follow-up')
        self.assertEqual(len(self.store.messages(first)), 4)

    def test_failed_stream_still_preserves_user_question(self):
        async def failed(*args, **kwargs):
            yield {'type': 'error', 'message': 'Offline'}

        self.namespace['process_query_streaming'] = failed
        first = self.send()
        self.assertEqual([row['role'] for row in self.store.messages(first)], ['user'])

    def test_context_is_restored_only_when_graph_memory_is_empty(self):
        first = self.send()
        owner = self.client.cookies.get('history_id')
        self.store.start_turn(owner, first, 'Current turn')
        tree = ast.parse((ROOT / 'agents/agent_decision.py').read_text())
        names = {'build_thread_config', 'restore_conversation_messages'}
        nodes = [node for node in tree.body if getattr(node, 'name', None) in names]
        namespace = {'Dict': dict, 'conversation_store': self.store, 'HumanMessage': HumanMessage, 'AIMessage': AIMessage}
        exec(compile(ast.Module(nodes, type_ignores=[]), 'agent_decision.py', 'exec'), namespace)
        graph = Mock()
        graph.get_state.return_value = SimpleNamespace(values={})
        restored = namespace['restore_conversation_messages'](graph, first)
        self.assertEqual([message.type for message in restored], ['human', 'ai'])
        self.assertNotIn('Current turn', [message.content for message in restored])
        graph.get_state.return_value = SimpleNamespace(values={'messages': restored})
        self.assertEqual(namespace['restore_conversation_messages'](graph, first), [])

    def test_forget_clears_only_the_selected_graph_checkpoint(self):
        tree = ast.parse((ROOT / 'agents/agent_decision.py').read_text())
        function = next(node for node in tree.body if getattr(node, 'name', None) == 'forget_conversation')
        memory = SimpleNamespace(storage={'one': {}, 'two': {}}, writes={('one', '', 'checkpoint'): {}, ('two', '', 'checkpoint'): {}})
        namespace = {'memory': memory}
        exec(compile(ast.Module([function], type_ignores=[]), 'agent_decision.py', 'exec'), namespace)
        namespace['forget_conversation']('one')
        self.assertEqual(memory.storage, {'two': {}})
        self.assertEqual(list(memory.writes), [('two', '', 'checkpoint')])

    def test_create_numbers_empty_conversations_without_reusing_deleted_numbers(self):
        first = self.client.post('/conversations')
        self.assertEqual(first.status_code, 201)
        first_id = first.json()['id']
        self.assertEqual(self.client.cookies.get('session_id'), first_id)
        self.assertEqual(self.store.messages(first_id), [])
        self.assertEqual(self.client.get('/conversations').json()['conversations'][0]['title'], '新对话1')
        self.client.delete(f'/conversations/{first_id}')
        second = self.client.post('/conversations').json()['id']
        self.assertNotEqual(first_id, second)
        self.assertEqual(self.client.get('/conversations').json()['conversations'][0]['title'], '新对话2')
        self.send('First turn')
        self.assertEqual(self.client.cookies.get('session_id'), second)
        self.assertEqual(len(self.store.messages(second)), 2)
        with TestClient(self.app, base_url='https://testserver') as other:
            other.post('/conversations')
            self.assertEqual(other.get('/conversations').json()['conversations'][0]['title'], '新对话1')

    def test_rename_persists_and_validates_titles(self):
        first = self.send()
        url = f'/conversations/{first}'
        response = self.client.patch(url, json={'title': '  我的咨询 <script>  '})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['title'], '我的咨询 <script>')
        self.assertEqual(self.client.get('/conversations').json()['conversations'][0]['title'], '我的咨询 <script>')
        self.assertEqual(ConversationStore(self.path).list(self.client.cookies.get('history_id'))[0]['title'], '我的咨询 <script>')
        for title in ['', '   ', 'x' * 81, 'bad\nname', 'bad\x00name']:
            with self.subTest(title=title):
                self.assertEqual(self.client.patch(url, json={'title': title}).status_code, 400)
        self.assertEqual(self.client.patch(url, json={}).status_code, 422)

    def test_export_includes_unicode_title_and_transcript_without_changing_active_chat(self):
        first = self.send('中文问题')
        self.client.patch(f'/conversations/{first}', json={'title': '随访记录'})
        second = self.client.post('/conversations').json()['id']
        response = self.client.get(f'/conversations/{first}/export')
        self.assertEqual(response.status_code, 200)
        self.assertIn('application/json', response.headers['content-type'])
        self.assertIn('attachment', response.headers['content-disposition'])
        self.assertEqual(response.headers['cache-control'], 'no-store')
        exported = response.json()
        self.assertEqual(exported['title'], '随访记录')
        self.assertEqual(exported['messages'][0], {'role': 'user', 'content': '中文问题', 'agent': ''})
        self.assertEqual(exported['messages'][1]['role'], 'assistant')
        self.assertNotIn('owner', exported)
        self.assertEqual(self.client.cookies.get('session_id'), second)

    def test_other_browser_cannot_rename_or_export(self):
        first = self.send()
        with TestClient(self.app, base_url='https://testserver') as other:
            other.post('/conversations')
            self.assertEqual(other.patch(f'/conversations/{first}', json={'title': 'Stolen'}).status_code, 404)
            self.assertEqual(other.get(f'/conversations/{first}/export').status_code, 404)
        self.client.delete(f'/conversations/{first}')
        self.assertEqual(self.client.get(f'/conversations/{first}/export').status_code, 404)


if __name__ == '__main__':
    unittest.main()
