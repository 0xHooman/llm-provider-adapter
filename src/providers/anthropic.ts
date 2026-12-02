import { loadSdk, parseArgs, parseDataUrl } from '../load';
import {
  CACHE_BOUNDARY,
  ChatMessage,
  ChatParams,
  ChatResponse,
  ContentPart,
  LLMProvider,
  ProviderOptions,
  ToolCall,
  ToolDefinition,
} from '../types';

/**
 * Claude 5-family models think by default. Their thinking counts toward
 * max_tokens, they accept an effort level, and they can decline a request
 * (stop_reason "refusal"). Older models get none of this special handling.
 */
export function isThinkingClaude(model?: string): boolean {
  return /^claude-(haiku|sonnet|opus|fable)-5/i.test(String(model || ''));
}

/** Room for thinking plus the reply, so a reply is never empty. */
const THINKING_MIN_MAX_TOKENS = 8192;

export interface AnthropicOptions extends ProviderOptions {
  /**
   * When a thinking model errors, refuses, or answers with neither text nor a
   * tool call, the same request is sent once more to this model. Leave unset
   * to surface the original result instead.
   */
  fallbackModel?: string;
  /** Prompt-cache lifetime for the static system prefix. Default '1h'. */
  cacheTtl?: '5m' | '1h';
  /** Called once per request with the token usage (for cost logging). */
  onUsage?: (u: ChatResponse['usage'] & { model: string }) => void;
}

// ── Pure translation helpers (exported for tests) ───────────────────────────

export function toAnthropicTools(tools: ToolDefinition[]) {
  return tools.map((t) => ({
    name: t.function.name,
    description: t.function.description,
    input_schema: t.function.parameters,
  }));
}

function toAnthropicContent(content: string | ContentPart[] | null): any {
  if (!Array.isArray(content)) return content || '';
  return content.map((p) => {
    if (p.type === 'image_url') {
      const img = parseDataUrl(p.image_url?.url);
      return img
        ? { type: 'image', source: { type: 'base64', media_type: img.mimeType, data: img.data } }
        : { type: 'text', text: '' };
    }
    return { type: 'text', text: p.text || '' };
  });
}

/**
 * OpenAI-style messages -> Anthropic messages + a separate system prompt.
 *
 * Two Anthropic rules that a naive translation breaks:
 *  1. Every tool_result must answer a tool_use from the latest assistant
 *     turn. Orphans (e.g. after history was trimmed) make the request fail.
 *  2. Parallel tool calls must be answered in ONE user message holding all
 *     the tool_result blocks. OpenAI sends one `tool` message per result, so
 *     consecutive results are merged here.
 */
export function toAnthropicMessages(messages: ChatMessage[]): { system: string; messages: any[] } {
  let system = '';
  const mapped: any[] = [];

  for (const msg of messages) {
    switch (msg.role) {
      case 'system':
        system += (system ? '\n\n' : '') + (typeof msg.content === 'string' ? msg.content : '');
        break;
      case 'user':
        mapped.push({ role: 'user', content: toAnthropicContent(msg.content) });
        break;
      case 'assistant':
        if (msg.tool_calls?.length) {
          const content: any[] = [];
          if (typeof msg.content === 'string' && msg.content) content.push({ type: 'text', text: msg.content });
          for (const tc of msg.tool_calls) {
            content.push({ type: 'tool_use', id: tc.id, name: tc.function.name, input: parseArgs(tc.function.arguments) });
          }
          mapped.push({ role: 'assistant', content });
        } else {
          mapped.push({ role: 'assistant', content: msg.content || '' });
        }
        break;
      case 'tool':
        mapped.push({
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: msg.tool_call_id, content: msg.content || '' }],
        });
        break;
    }
  }

  const onlyToolResults = (arr: unknown) =>
    Array.isArray(arr) && arr.length > 0 && arr.every((b: any) => b.type === 'tool_result');

  const cleaned: any[] = [];
  let activeToolIds = new Set<string>();
  for (const msg of mapped) {
    if (msg.role === 'assistant' && Array.isArray(msg.content)) {
      activeToolIds = new Set(msg.content.filter((b: any) => b.type === 'tool_use').map((b: any) => b.id));
      cleaned.push(msg);
      continue;
    }
    if (msg.role === 'user' && Array.isArray(msg.content)) {
      const valid = msg.content.filter((b: any) => b.type !== 'tool_result' || activeToolIds.has(b.tool_use_id));
      if (!valid.length) continue;
      const last = cleaned[cleaned.length - 1];
      if (last && last.role === 'user' && onlyToolResults(last.content) && onlyToolResults(valid)) {
        last.content = [...last.content, ...valid];
        continue;
      }
      cleaned.push({ ...msg, content: valid });
      continue;
    }
    cleaned.push(msg);
  }

  return { system, messages: cleaned };
}

/**
 * Split the system prompt on CACHE_BOUNDARY: the static prefix is marked for
 * caching, the dynamic tail is not. Without the marker it is sent as is.
 */
export function toAnthropicSystem(system: string, ttl: '5m' | '1h' = '1h'): any {
  if (!system) return undefined;
  const idx = system.indexOf(CACHE_BOUNDARY);
  if (idx <= 0) return system;
  const staticPart = system.slice(0, idx);
  const dynamicPart = system.slice(idx + CACHE_BOUNDARY.length);
  const blocks: any[] = [{ type: 'text', text: staticPart, cache_control: { type: 'ephemeral', ttl } }];
  if (dynamicPart.trim()) blocks.push({ type: 'text', text: dynamicPart });
  return blocks;
}

/** A reply is usable if it has a tool call or non-empty text. */
export function isUsableReply(res: any): boolean {
  return Array.isArray(res?.content) && res.content.some((b: any) =>
    b?.type === 'tool_use' || (b?.type === 'text' && String(b.text || '').trim().length > 0));
}

export function fromAnthropicResponse(res: any): ChatResponse {
  let content: string | null = null;
  let toolCalls: ToolCall[] | null = null;
  for (const block of res.content || []) {
    if (block.type === 'text') content = (content || '') + block.text;
    if (block.type === 'tool_use') {
      (toolCalls ||= []).push({
        id: block.id,
        type: 'function',
        function: { name: block.name, arguments: JSON.stringify(block.input ?? {}) },
      });
    }
  }
  const input = res.usage?.input_tokens || 0;
  const output = res.usage?.output_tokens || 0;
  return {
    content,
    toolCalls,
    usage: {
      promptTokens: input,
      completionTokens: output,
      totalTokens: input + output,
      cacheReadTokens: res.usage?.cache_read_input_tokens || 0,
      cacheWriteTokens: res.usage?.cache_creation_input_tokens || 0,
    },
    model: res.model,
    finishReason: res.stop_reason === 'tool_use' ? 'tool_calls' : res.stop_reason || 'stop',
  };
}

// ── Provider ────────────────────────────────────────────────────────────────

export class AnthropicProvider implements LLMProvider {
  readonly name = 'anthropic' as const;
  private client: any = null;

  constructor(private readonly opts: AnthropicOptions) {
    if (!opts.apiKey) throw new Error('AnthropicProvider: apiKey is required');
  }

  private async getClient() {
    if (!this.client) {
      const { default: Anthropic } = await loadSdk('@anthropic-ai/sdk');
      this.client = new Anthropic({ apiKey: this.opts.apiKey });
    }
    return this.client;
  }

  async chat(params: ChatParams): Promise<ChatResponse> {
    const client = await this.getClient();
    const { system, messages } = toAnthropicMessages(params.messages);

    const body: any = {
      model: params.model || this.opts.defaultModel || 'claude-haiku-5-5',
      max_tokens: params.maxTokens || this.opts.defaultMaxTokens || 1024,
      messages,
    };
    const sys = toAnthropicSystem(system, this.opts.cacheTtl);
    if (sys) body.system = sys;
    if (params.tools?.length) body.tools = toAnthropicTools(params.tools);

    const thinking = isThinkingClaude(body.model);
    const requestedMax = body.max_tokens;
    if (thinking) {
      body.max_tokens = Math.max(Number(body.max_tokens) || 0, THINKING_MIN_MAX_TOKENS);
      if (params.effort) body.output_config = { effort: params.effort };
    } else if (params.temperature !== undefined) {
      body.temperature = params.temperature;
    }

    let res: any;
    if (!thinking || !this.opts.fallbackModel) {
      res = await client.messages.create(body);
    } else {
      // Never leave the user without an answer: on an error, a refusal or an
      // empty reply, retry the same request once on the fallback model.
      let why = '';
      try {
        res = await client.messages.create(body);
        if (res?.stop_reason === 'refusal') why = 'refusal';
        else if (!isUsableReply(res)) why = `empty reply (stop=${res?.stop_reason})`;
      } catch (err: any) {
        why = `error: ${err?.status || ''} ${err?.message || ''}`.trim().slice(0, 160);
      }
      if (why) {
        const fb: any = { ...body, model: this.opts.fallbackModel, max_tokens: requestedMax };
        delete fb.output_config;
        res = await client.messages.create(fb);
      }
    }

    const out = fromAnthropicResponse(res);
    this.opts.onUsage?.({ ...out.usage, model: out.model });
    return out;
  }
}
