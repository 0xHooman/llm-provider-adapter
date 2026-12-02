import { AnthropicOptions, AnthropicProvider } from './providers/anthropic';
import { GeminiProvider } from './providers/gemini';
import { OpenAIProvider } from './providers/openai';
import { ChatMessage, ChatParams, ChatResponse, LLMProvider, ProviderName, ProviderOptions } from './types';

export * from './types';
export { AnthropicProvider, isThinkingClaude } from './providers/anthropic';
export { OpenAIProvider } from './providers/openai';
export { GeminiProvider } from './providers/gemini';

/** Build a provider by name, e.g. from an env var or a per-tenant setting. */
export function createProvider(name: ProviderName, opts: ProviderOptions | AnthropicOptions): LLMProvider {
  switch (name) {
    case 'anthropic': return new AnthropicProvider(opts);
    case 'gemini': return new GeminiProvider(opts);
    case 'openai': return new OpenAIProvider(opts);
    default: throw new Error(`Unknown provider: ${name as string}`);
  }
}

export type ToolHandler = (args: Record<string, unknown>) => Promise<unknown> | unknown;

export interface ToolLoopOptions extends ChatParams {
  handlers: Record<string, ToolHandler>;
  /** Hard stop on model round-trips, so a confused model cannot loop forever. Default 6. */
  maxSteps?: number;
}

export interface ToolLoopResult {
  response: ChatResponse;
  /** The full conversation, including tool calls and their results. */
  messages: ChatMessage[];
  steps: number;
}

/**
 * Let the model call tools until it answers in plain text.
 *
 * Each round: send the conversation, run every tool the model asked for,
 * append the results, repeat. A failing tool does not crash the loop; its
 * error is handed back to the model as the tool result so it can recover.
 */
export async function runToolLoop(provider: LLMProvider, opts: ToolLoopOptions): Promise<ToolLoopResult> {
  const { handlers, maxSteps = 6, ...params } = opts;
  const messages: ChatMessage[] = [...params.messages];

  for (let step = 1; step <= maxSteps; step++) {
    const response = await provider.chat({ ...params, messages });
    if (!response.toolCalls?.length) return { response, messages, steps: step };

    messages.push({ role: 'assistant', content: response.content, tool_calls: response.toolCalls });

    for (const call of response.toolCalls) {
      const handler = handlers[call.function.name];
      let result: unknown;
      try {
        if (!handler) throw new Error(`no handler for tool "${call.function.name}"`);
        result = await handler(JSON.parse(call.function.arguments || '{}'));
      } catch (err: any) {
        result = { error: err?.message || String(err) };
      }
      messages.push({
        role: 'tool',
        tool_call_id: call.id,
        name: call.function.name,
        content: typeof result === 'string' ? result : JSON.stringify(result),
      });
    }
  }

  throw new Error(`runToolLoop: no final answer after ${maxSteps} steps`);
}
