export interface LiveRecord { window_id: number; rep_id: string; payload_bytes: number | null; cloud_ms: number | null; t_unix: number | null; peer: string }
export interface LiveHealthRow { t_unix?: number | null; temp_c?: number | null; throttled?: number | null; mem_avail_mb?: number | null; edge_rss_mb?: number | null; load1?: number | null }
export interface LiveData {
  window_s: number
  status: 'streaming' | 'idle' | 'no_data'
  last_seen_s: number | null
  peers: Record<string, number>
  stats: null | {
    n: number; n_windows: number; windows_per_min: number | null; wire_bytes_per_s: number | null
    rep_share: Record<string, number>; cloud_ms_median: number | null; cloud_ms_p95: number | null
  }
  recent: LiveRecord[]
  health: null | { latest: LiveHealthRow; series: { t_unix: number; temp_c: number | null }[] }
}
