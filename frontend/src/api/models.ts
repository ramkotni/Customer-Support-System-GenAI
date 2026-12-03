import type { ModelCatalog } from '../types';
import { request } from './client';

/**
 * The model catalogue behind the picker (`GET /models`).
 *
 * Fetched once on mount: it changes only when the server's API keys change,
 * which means a restart anyway.
 */
export async function listModels(): Promise<ModelCatalog> {
  return request<ModelCatalog>('/models');
}
