/**
 * One message / tool format for every provider.
 *
 * The OpenAI chat format is the lingua franca: callers build messages and tool
 * definitions once in this shape, and each provider translates them on the way
 * in and translates the answer back on the way out.
 */

export type Role = 'system' | 'user' | 'assistant' | 'tool';

export interface TextPart {
  type: 'text';
  text: string;
}

/** Images travel as data URLs: `data:image/png;base64,....` */
export interface ImagePart {
  type: 'image_url';
  image_url: { url: string };
}

export type ContentPart = TextPart | ImagePart;

export interface ToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}

export interface ChatMessage {
  role: Role;
  content: string | ContentPart[] | null;
  /** assistant only: the tools the model asked to run */
  tool_calls?: ToolCall[];
  /** tool only: which call this result answers */
  tool_call_id?: string;
  /** tool only: the tool's name (Gemini needs it) */
  name?: string;
}

export interface ToolDefinition {
  type: 'function';
  function: {
    name: string;
    description: string;
    /** JSON Schema for the arguments */
    parameters: Record<string, unknown>;
  };
}

export type Effort = 'low' | 'medium' | 'high';

export interface ChatParams {
  messages: ChatMessage[];
  model?: string;
  tools?: ToolDefinition[];
  maxTokens?: number;
  temperature?: number;
  /** Claude 5-family only; ignored by models that don't take it. */
  effort?: Effort;
}

export interface Usage {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  /** Anthropic prompt caching, when used */
  cacheReadTokens?: number;
  cacheWriteTokens?: number;
}

export interface ChatResponse {
  content: string | null;
  toolCalls: ToolCall[] | null;
  usage: Usage;
  model: string;
  /** 'stop' | 'tool_calls' | provider-specific reason */
  finishReason: string;
}

export interface LLMProvider {
  readonly name: ProviderName;
  chat(params: ChatParams): Promise<ChatResponse>;
}

export type ProviderName = 'openai' | 'anthropic' | 'gemini';

export interface ProviderOptions {
  apiKey: string;
  /** Used when a call does not name a model. */
  defaultModel?: string;
  /** Used when ChatParams.maxTokens is not given. Default 1024. */
  defaultMaxTokens?: number;
}

/**
 * Put this marker in a system prompt to split it into a cacheable static
 * prefix and a per-request dynamic tail (Anthropic prompt caching).
 * Providers without caching simply remove it.
 */
export const CACHE_BOUNDARY = '\n\n===CACHE_BOUNDARY===\n\n';
