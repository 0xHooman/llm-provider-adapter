# llm-provider-adapter

[![CI](https://github.com/0xHooman/llm-provider-adapter/actions/workflows/ci.yml/badge.svg)](https://github.com/0xHooman/llm-provider-adapter/actions/workflows/ci.yml)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?logo=typescript&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

One chat and tool-calling interface over **Claude, OpenAI and Gemini**. You write messages and tools once, in the OpenAI format, and switch providers with a setting rather than a rewrite.

It was extracted from a production CRM, where the same assistant code runs on whichever provider a customer has configured.

## What it handles

- **One message format in, one response format out.** Each provider translates on the way in and back on the way out, covering text, images (data URLs) and tool calls.
- **Anthropic's tool-result rules.** Parallel tool results are merged into one message, and results whose call is no longer in the history are dropped. A naive OpenAI-to-Anthropic translation hits both and gets a 400.
- **Prompt caching.** Put `CACHE_BOUNDARY` between the static and dynamic parts of a system prompt. On Claude the static prefix is cached (1-hour TTL by default). Other providers just remove the marker.
- **Claude 5-family models.** Room for thinking in `max_tokens`, an `effort` setting, and an optional one-time retry on a fallback model if the reply is a refusal, an error or empty.
- **Tool loop.** `runToolLoop` keeps calling tools until the model answers in text. A failing tool is reported back to the model instead of crashing, and there's a hard step limit.
- **Usage reporting**, including cache reads and writes, so you can log cost per call.
- **SDKs load lazily** and are optional peer dependencies, so install only the ones you use.

## Install

```bash
npm install llm-provider-adapter @anthropic-ai/sdk   # plus openai and/or @google/generative-ai if needed
```

## Use

```ts
import { createProvider, runToolLoop, CACHE_BOUNDARY } from 'llm-provider-adapter';

const llm = createProvider(process.env.LLM_PROVIDER as 'anthropic' | 'openai' | 'gemini', {
  apiKey: process.env.LLM_API_KEY!,
});

const { response } = await runToolLoop(llm, {
  messages: [
    { role: 'system', content: `You are a support assistant.${CACHE_BOUNDARY}Today is ${new Date().toDateString()}.` },
    { role: 'user', content: 'Where is order 1042?' },
  ],
  tools: [{
    type: 'function',
    function: {
      name: 'get_order',
      description: 'Look up an order by number',
      parameters: { type: 'object', properties: { id: { type: 'number' } }, required: ['id'] },
    },
  }],
  handlers: { get_order: async ({ id }) => ({ id, status: 'shipped' }) },
});

console.log(response.content);
```

### Claude with a fallback and cost logging

```ts
import { AnthropicProvider } from 'llm-provider-adapter';

const claude = new AnthropicProvider({
  apiKey: process.env.ANTHROPIC_API_KEY!,
  defaultModel: 'claude-haiku-5-5',
  fallbackModel: 'claude-haiku-4-5',
  onUsage: (u) => console.log(`${u.model} in=${u.promptTokens} out=${u.completionTokens} cache_read=${u.cacheReadTokens}`),
});

await claude.chat({ messages: [{ role: 'user', content: 'Summarise this ticket…' }], effort: 'low' });
```

## Test

```bash
npm install
npm test
```

The tests cover the message translation and the tool loop without calling any API.

## Licence

MIT
