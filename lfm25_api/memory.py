from collections import OrderedDict
from time import time
from uuid import uuid4

from lfm25_api.config import settings
from lfm25_api.schemas import ChatMessage


class Conversation:
    def __init__(self, conversation_id: str, system_prompt: str):
        self.id = conversation_id
        self.system_prompt = system_prompt
        self.messages: list[ChatMessage] = []
        self.created_at = time()
        self.updated_at = time()

    def add_message(self, message: ChatMessage) -> None:
        self.messages.append(message)
        self.updated_at = time()

        if len(self.messages) > settings.max_messages_per_conversation:
            self.messages = self.messages[-settings.max_messages_per_conversation :]

    def get_messages_for_inference(self) -> list[ChatMessage]:
        system_msg = ChatMessage(role="system", content=self.system_prompt)
        return [system_msg, *self.messages]

    def clear(self) -> None:
        self.messages = []
        self.updated_at = time()


class ConversationMemory:
    def __init__(self, max_conversations: int = settings.max_conversations):
        self._conversations: OrderedDict[str, Conversation] = OrderedDict()
        self._max_conversations = max_conversations

    def create(self, system_prompt: str | None = None) -> Conversation:
        conversation_id = f"conv-{uuid4().hex[:12]}"
        prompt = system_prompt or settings.default_system_prompt
        conversation = Conversation(conversation_id, prompt)
        self._conversations[conversation_id] = conversation
        self._evict_if_needed()
        return conversation

    def get(self, conversation_id: str) -> Conversation | None:
        return self._conversations.get(conversation_id)

    def get_or_create(
        self, conversation_id: str | None, system_prompt: str | None = None
    ) -> Conversation:
        if conversation_id and conversation_id in self._conversations:
            return self._conversations[conversation_id]
        return self.create(system_prompt)

    def delete(self, conversation_id: str) -> bool:
        if conversation_id in self._conversations:
            del self._conversations[conversation_id]
            return True
        return False

    def list_all(self) -> list[Conversation]:
        return list(self._conversations.values())

    def _evict_if_needed(self) -> None:
        while len(self._conversations) > self._max_conversations:
            self._conversations.popitem(last=False)


memory = ConversationMemory()
