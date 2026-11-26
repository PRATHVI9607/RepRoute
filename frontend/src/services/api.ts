import type { ArtifactsResponse, Overview, SearchResponse } from '../types/api'
const base = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000/api'
async function get<T>(path: string): Promise<T> {
  const response = await fetch(`${base}${path}`)
  if (!response.ok) throw new Error(`API request failed (${response.status})`)
  return response.json() as Promise<T>
}
export const api = {
  docsUrl: `${base.replace(/\/api\/?$/, '')}/docs`,
  health: () => get<{ status: string }>('/health'),
  overview: () => get<Overview>('/overview'),
  artifacts: () => get<ArtifactsResponse>('/artifacts'),
  project: () => get<Record<string, unknown>>('/project'),
  section: <T>(path: string) => get<T>(path),
  search: (query: string) => get<SearchResponse>(`/search?q=${encodeURIComponent(query)}`),
}
