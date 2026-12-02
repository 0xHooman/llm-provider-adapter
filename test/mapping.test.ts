import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  fromAnthropicResponse,
  isThinkingClaude,
  toAnthropicMessages,
  toAnthropicSystem,
} from '../src/providers/anthropic';
import { toGeminiChat } from '../src/providers/gemini';
import { runToolLoop } from '../src/index';
import { CACHE_BOUNDARY, ChatMessage, ChatParams, ChatResponse, LLMProvider } from '../src/types';

const call = (id: string, name: string, args = {}) => ({
  id, type: 'function' as const, function: { name, arguments: JSON.stringify(args) },
});

test('system messages are lifted out and joined', () => {
  const { system, messages } = toAnthropicMessages([
    { role: 'system', content: 'A' },
    { role: 'system', content: 'B' },
    { role: 'user', content: 'hi' },
  ]);
  assert.equal(system, 'A\n\nB');
  assert.deepEqual(messages, [{ role: 'user', content: 'hi' }]);
});

test('parallel tool results are merged into one user message', () => {
  const { messages } = toAnthropicMessages([
    { role: 'user', content: 'weather in two cities' },
    { role: 'assistant', content: null, tool_calls: [call('t1', 'weather'), call('t2', 'weather')] },
    { role: 'tool', tool_call_id: 't1', content: 'sunny' },
    { role: 'tool', tool_call_id: 't2', content: 'rain' },
  ]);
  assert.equal(messages.length, 3);
  assert.deepEqual(messages[2].content.map((b: any) => b.tool_use_id), ['t1', 't2']);
});

test('orphan tool results are dropped', () => {
  const { messages } = toAnthropicMessages([
    { role: 'user', content: 'hi' },
    { role: 'tool', tool_call_id: 'gone', content: 'stale' },
  ]);
  assert.deepEqual(messages, [{ role: 'user', content: 'hi' }]);
});

test('data-URL images become base64 image blocks', () => {
  const { messages } = toAnthropicMessages([
    { role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } }] },
  ]);
  assert.deepEqual(messages[0].content[0], {
    type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'AAAA' },
  });
});

test('cache boundary splits the system prompt', () => {
  const blocks = toAnthropicSystem(`static rules${CACHE_BOUNDARY}today is Monday`);
  assert.equal(blocks.length, 2);
  assert.deepEqual(blocks[0].cache_control, { type: 'ephemeral', ttl: '1h' });
  assert.equal(blocks[1].text, 'today is Monday');
  assert.equal(toAnthropicSystem('plain'), 'plain');
});

test('thinking-model detection', () => {
  assert.equal(isThinkingClaude('claude-haiku-5-5'), true);
  assert.equal(isThinkingClaude('claude-sonnet-4-6'), false);
  assert.equal(isThinkingClaude(undefined), false);
});

test('Anthropic response maps back to the common shape', () => {
  const out = fromAnthropicResponse({
    model: 'm', stop_reason: 'tool_use',
    content: [{ type: 'text', text: 'checking' }, { type: 'tool_use', id: 'x', name: 'lookup', input: { q: 1 } }],
    usage: { input_tokens: 10, output_tokens: 5, cache_read_input_tokens: 7 },
  });
  assert.equal(out.finishReason, 'tool_calls');
  assert.equal(out.toolCalls?.[0].function.arguments, '{"q":1}');
  assert.equal(out.usage.totalTokens, 15);
  assert.equal(out.usage.cacheReadTokens, 7);
});

test('Gemini: last user turn is separate, history keeps images', () => {
  const { history, lastUserParts, systemInstruction } = toGeminiChat([
    { role: 'system', content: 'be brief' },
    { role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/jpeg;base64,BBBB' } }] },
    { role: 'assistant', content: 'a cat' },
    { role: 'user', content: 'what colour?' },
  ]);
  assert.equal(systemInstruction, 'be brief');
  assert.equal(history[0].parts[0].inlineData.mimeType, 'image/jpeg');
  assert.deepEqual(lastUserParts, [{ text: 'what colour?' }]);
});

/** A scripted provider: returns the queued responses in order. */
class ScriptedProvider implements LLMProvider {
  readonly name = 'openai' as const;
  seen: ChatMessage[][] = [];
  constructor(private queue: Partial<ChatResponse>[]) {}
  async chat(p: ChatParams): Promise<ChatResponse> {
    this.seen.push([...p.messages]);
    const next = this.queue.shift() || {};
    return {
      content: null, toolCalls: null, model: 'fake', finishReason: 'stop',
      usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 }, ...next,
    };
  }
}

test('tool loop runs tools and returns the final answer', async () => {
  const provider = new ScriptedProvider([
    { toolCalls: [call('c1', 'add', { a: 2, b: 3 })] },
    { content: 'The answer is 5' },
  ]);
  const { response, steps, messages } = await runToolLoop(provider, {
    messages: [{ role: 'user', content: '2+3?' }],
    handlers: { add: (a: any) => a.a + a.b },
  });
  assert.equal(response.content, 'The answer is 5');
  assert.equal(steps, 2);
  assert.equal(messages.at(-1)?.content, '5');
});

test('a failing tool is reported to the model, not thrown', async () => {
  const provider = new ScriptedProvider([{ toolCalls: [call('c1', 'missing')] }, { content: 'sorry' }]);
  const { messages } = await runToolLoop(provider, { messages: [{ role: 'user', content: 'x' }], handlers: {} });
  assert.match(String(messages.at(-1)?.content), /no handler/);
});

test('the loop stops after maxSteps', async () => {
  const forever = { toolCalls: [call('c', 'noop')] };
  const provider = new ScriptedProvider([forever, forever, forever]);
  await assert.rejects(
    runToolLoop(provider, { messages: [{ role: 'user', content: 'x' }], handlers: { noop: () => 'ok' }, maxSteps: 3 }),
    /after 3 steps/,
  );
});
