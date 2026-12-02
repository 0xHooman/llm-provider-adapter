import { loadSdk } from '../load';
import { CACHE_BOUNDARY, ChatParams, ChatResponse, LLMProvider, ProviderOptions } from '../types';

export class OpenAIProvider implements LLMProvider {
  readonly name = 'openai' as const;
  private client: any = null;

  constructor(private readonly opts: ProviderOptions) {
    if (!opts.apiKey) throw new Error('OpenAIProvider: apiKey is required');
  }

  private async getClient() {
    if (!this.client) {
      const { default: OpenAI } = await loadSdk('openai');
      this.client = new OpenAI({ apiKey: this.opts.apiKey });
    }
    return this.client;
  }

  async chat(params: ChatParams): Promise<ChatResponse> {
    const client = await this.getClient();

    // OpenAI caches long prefixes automatically; the marker is just removed.
    const messages = params.messages.map((m) =>
      m.role === 'system' && typeof m.content === 'string'
        ? { ...m, content: m.content.replace(CACHE_BOUNDARY, '\n\n') }
        : m,
    );

    const body: Record<string, unknown> = {
      model: params.model || this.opts.defaultModel || 'gpt-4o-mini',
      messages,
      max_tokens: params.maxTokens || this.opts.defaultMaxTokens || 1024,
      temperature: params.temperature ?? 0.7,
    };
    if (params.tools?.length) body.tools = params.tools;

    const res = await client.chat.completions.create(body);
    const choice = res.choices[0];

    return {
      content: choice.message.content,
      toolCalls: choice.message.tool_calls?.length ? choice.message.tool_calls : null,
      usage: {
        promptTokens: res.usage?.prompt_tokens || 0,
        completionTokens: res.usage?.completion_tokens || 0,
        totalTokens: res.usage?.total_tokens || 0,
      },
      model: res.model,
      finishReason: choice.finish_reason,
    };
  }
}
