import { cloneElement, type ReactElement, type ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Section } from '../src/pages/Section'
import { Overview } from '../src/pages/Overview'
import { api } from '../src/services/api'
import { AppShell } from '../src/layouts/AppShell'
import { useLocation } from 'react-router-dom'
import { classifyPolicyGroup } from '../src/components/SelectionView'
import { MetricCard } from '../src/components/KpiCard'
import { categoryBarSize, CHART_MARGIN } from '../src/components/chartConfig'
import { NetworkView } from '../src/components/NetworkView'
import stylesheet from '../src/styles.css?raw'

vi.mock('../src/services/api', () => ({ api: { docsUrl: 'http://localhost:8000/docs', health: vi.fn(), overview: vi.fn(), artifacts: vi.fn(), section: vi.fn(), search: vi.fn() } }))
vi.mock('recharts', async importOriginal => {
  const actual = await importOriginal<typeof import('recharts')>()
  return {
    ...actual,
    ResponsiveContainer: ({ children }: { children: ReactNode }) =>
      cloneElement(children as ReactElement, { width: 640, height: 260 }),
  }
})

const overviewFixture = {
  registry: { status: 'available', reason: null, source: 'test fixture' },
  run_count: 2, dataset_count: 2, latest_run: null, freshness: 'test fixture', registry_counts: { root_paderborn: 1, transfer: 1, total_readable: 2, report_snapshot_runs: 1 }, processed_dataset_count: 1,
  provenance: {}, representation_count: null, representation_profiles_available: null,
  datasets: [
    { id: 'demo-a', title: 'Fixture A', config_path: 'test fixture', windows_path: null, available: true, registry_runs: 1, reference_model: null, bottleneck: null, split_manifests: [], window_count: 3, class_distribution: { '0': 2, '1': 1 }, details_availability: 'Test fixture only.', designation: 'test fixture', modality: null, sample_rate_hz: null, configured_window_samples: null, physical_unit: null, configuration_variants: ['fixture'], window_variants: [], available_experiments: ['e2'], configured_status: 'configured', processed_status: 'processed', evaluated_status: 'evaluated', compatible_experiment_runs: 1 },
    { id: 'demo-b', title: 'Fixture B', config_path: 'test fixture', windows_path: null, available: false, registry_runs: 1, reference_model: null, bottleneck: null, split_manifests: [], window_count: null, class_distribution: null, details_availability: 'Test fixture only.', designation: 'test fixture', modality: null, sample_rate_hz: null, configured_window_samples: null, physical_unit: null, configuration_variants: ['fixture'], window_variants: [], available_experiments: [], configured_status: 'configured', processed_status: 'not present', evaluated_status: 'not evaluated', compatible_experiment_runs: 0 },
  ],
}
let comparisonMode: 'compatible' | 'incompatible' = 'incompatible'
const localStore = new Map<string, string>()
const memoryStorage = {
  getItem: (key: string) => localStore.get(key) ?? null,
  setItem: (key: string, value: string) => { localStore.set(key, String(value)) },
  removeItem: (key: string) => { localStore.delete(key) },
  clear: () => localStore.clear(),
}

function mount(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}><MemoryRouter initialEntries={[path]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}><Routes><Route path="*" element={<Section section={path.split('?')[0].slice(1) || 'datasets'} />} /></Routes></MemoryRouter></QueryClientProvider>)
}

function mountOverview() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}><MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}><Overview/></MemoryRouter></QueryClientProvider>)
}

function CurrentLocation(){const location=useLocation();return <output data-testid="location">{location.pathname}{location.search}</output>}
function mountShell(){const client=new QueryClient({defaultOptions:{queries:{retry:false}}});return render(<QueryClientProvider client={client}><MemoryRouter initialEntries={['/']} future={{v7_startTransition:true,v7_relativeSplatPath:true}}><Routes><Route element={<AppShell/>}><Route path="/" element={<CurrentLocation/>}/><Route path="/datasets" element={<CurrentLocation/>}/></Route></Routes></MemoryRouter></QueryClientProvider>)}

beforeEach(() => {
  localStore.clear()
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: memoryStorage })
  document.documentElement.dataset.theme = 'light'
  vi.clearAllMocks()
  comparisonMode = 'incompatible'
  vi.mocked(api.overview).mockResolvedValue(overviewFixture as never)
  vi.mocked(api.health).mockResolvedValue({ status: 'ok' })
  vi.mocked(api.search).mockResolvedValue({ query: 'PU', total: 1, groups: [{ kind: 'Datasets', total: 1, items: [{ id: 'pu-v1', title: 'Paderborn PU', subtitle: 'Primary benchmark · evaluated', href: '/datasets?dataset=pu-v1' }] }] })
  vi.mocked(api.artifacts).mockResolvedValue({ items: [{ path: 'experiments/e3/summary.json', kind: 'JSON', status: 'available', modified_utc: null, size_bytes: 12, scientific_status: 'exploratory' }], total: 1, freshness_basis: 'test fixture', offset: 0, limit: 200 })
  vi.mocked(api.section).mockImplementation(async path => {
    if (path.startsWith('/representations')) return {
      items: [
        { id: 'r0_raw', profile_available: true, payload_mean_bytes: 100, payload_q95_bytes: 110, wire_mean_bytes: 128, compression_ratio: 1, encode_ms: 0.1, encode_q95_ms: 0.2, decode_ms: 0, cloud_head_ms: 1, macro_f1_vs_labels: 0.9, disagreement_vs_reference: 0, disagreement_sd: 0, source: 'test fixture' },
        { id: 'r1_compact', profile_available: true, payload_mean_bytes: 50, payload_q95_bytes: 55, wire_mean_bytes: 78, compression_ratio: 2, encode_ms: 0.2, encode_q95_ms: 0.3, decode_ms: 0, cloud_head_ms: 2, macro_f1_vs_labels: 0.8, disagreement_vs_reference: 0.1, disagreement_sd: 0.01, source: 'test fixture' },
      ],
      dataset: null, framing_overhead_bytes: 28, profile_status: 'available', profile_reason: null, profile_source: 'test fixture',
      payload_unit: 'test fixture', compression_ratio_definition: 'test fixture', disagreement_definition: 'test fixture',
    }
    if (path.startsWith('/certification')) return { experiment: 'e2', dataset: null, records: [], hypotheses: {}, safe_set_composition: { status: 'unavailable', reason: 'Test fixture only.' }, safe_set_results: [], safe_set_results_status: 'unavailable', safe_set_results_reason: 'Test fixture only.', safe_set_results_source: null, calibration_units: null, fold_count: null, source: 'test fixture', status: 'available', reason: null }
    if (path.startsWith('/selection-cost')) return { experiment: 'e3', dataset: null, scenario: null, policies: [], summary: null, source: 'test fixture', status: 'available', reason: null, selection_distribution: { status: 'unavailable', reason: 'Test fixture only.' } }
    if (path.startsWith('/network-runtime')) return { experiment: 'e7', dataset: null, backend: 'test fixture', rows: [], framing_overhead_bytes: 28, source: 'test fixture', status: 'available', reason: null }
    if (path.startsWith('/decisions')) return { status: 'unavailable', experiment: 'e3', total: null, items: [], reason: 'Not available in the current experiment artifacts.', source: null }
    if (path.startsWith('/decision-traces/runs?')) return { status: 'unavailable', items: [{ run_id: 'historic-run', experiment: 'e3', dataset: 'pu-v1', trace_available: false, trace_status: 'not recorded for this historical run' }], total: 1, available_count: 0, unavailable_count: 1, reason: 'No versioned per-window traces are recorded for the matching runs.', source: 'test fixture' }
    if (path.startsWith('/artifacts?')) return { items: [{ path: 'experiments/e3/summary.json', kind: 'JSON', status: 'available', modified_utc: null, size_bytes: 12, scientific_status: 'exploratory' }], total: 1, freshness_basis: 'test fixture', offset: 0, limit: 200 }
    if (path.startsWith('/experiments/compare')) return comparisonMode === 'compatible'
      ? { status: 'compatible', category: 'strictly_comparable', run_ids: ['run-a','run-b'], items: [{run_id:'run-a',experiment:'e3',config_hash:'same',seed:1,git_sha:'sha-a',created_utc:'t1',params:{dataset:'demo-a'}},{run_id:'run-b',experiment:'e3',config_hash:'same',seed:2,git_sha:'sha-b',created_utc:'t2',params:{dataset:'demo-a'}}], metrics: [{metric:'cost', 'run-a':1, 'run-b':2, delta_vs_first:{'run-a':0,'run-b':1}}], compatibility: { runs: {}, differing_fields: [], missing_required_fields: [] }, reason: 'Conditions match.', metric_comparison: 'Test fixture metrics.', source: 'test fixture' }
      : { status: 'incompatible', category: 'not_comparable', run_ids: ['run-a','run-b'], items: [], metrics: [], compatibility: { runs: {}, differing_fields: ['dataset'], missing_required_fields: [] }, reason: 'Runs differ on required comparison conditions: dataset/task.', metric_comparison: 'Test fixture metrics.', source: 'test fixture' }
    if (path.startsWith('/experiments?')) return { status: 'available', total: 2, offset: 0, limit: 100, unavailable_registries: [], source: 'test fixture', items: [
      { run_id: 'run-a', experiment: 'e3', config_hash: 'hash-a', seed: 1, git_sha: 'sha-a', created_utc: 't1', params: { dataset: 'demo-a', policy: 's0' }, metrics: { cost: 1 } },
      { run_id: 'run-b', experiment: 'e3', config_hash: 'hash-b', seed: 2, git_sha: 'sha-b', created_utc: 't2', params: { dataset: 'demo-b', policy: 's0' }, metrics: { cost: 2 } },
    ] }
    if (path.startsWith('/hypotheses')) return { question: 'Test fixture question', items: [{ id: 'H1', statement: 'Fixture hypothesis', metric: null, threshold: null, status: 'inconclusive', preregistered: true, threshold_pass: null, raw_p_value: null, holm_adjusted_p_value: null, effect_size: null, confidence_interval: null, interpretation: null, source: 'test fixture' }], correction: null, source: 'test fixture' }
    return {}
  })
})
afterEach(() => cleanup())

describe('research dashboards (fixtures are test-only)', () => {
  it('renders the research overview route from its service payload', async () => {
    mountOverview()
    expect(await screen.findByRole('heading', { name: 'Research overview' })).toBeTruthy()
  })

  it.each([
    ['certification', 'Certification Analysis'],
    ['selection', 'Selection & Cost Analysis'],
    ['network', 'Network & System Evaluation'],
    ['artifacts', 'Research Artifacts'],
  ])('renders the %s route with its empty or sourced state', async (section, title) => {
    mount('/' + section)
    expect(await screen.findByRole('heading', { name: title })).toBeTruthy()
  })

  it('keeps certification card labels, values, and unavailable states aligned by variant', async () => {
    const view = mount('/certification')
    expect(await screen.findByRole('heading', { name: 'Certification Analysis' })).toBeTruthy()
    await waitFor(() => expect(view.container.querySelectorAll('.certification-metrics .metric-card')).toHaveLength(4))
    expect(view.container.querySelector('.metric-card--text .metric-card__value')?.textContent).toBe('Paderborn PU · e2')
    expect(view.container.querySelectorAll('.certification-metrics .metric-card--unavailable')).toHaveLength(3)
  })

  it('renders long network backend metadata with the descriptive text variant', () => {
    const backend = 'loopback sockets, token-bucket pacing, same laptop as the DES (no Pi), 300 windows per rate'
    const view = render(<NetworkView data={{ experiment:'e7', dataset:null, backend, rows:[], framing_overhead_bytes:28, source:'fixture', status:'available', reason:null, observations_per_setting:300, measurement_classification:'measured and simulated', test_environment:'fixture' }}/> )
    const card = view.container.querySelector('.network-metrics .metric-card--text')
    expect(card?.querySelector('.metric-card__value')?.textContent).toBe(backend)
    expect(card?.querySelector('.metric-card__value')).toBeTruthy()
  })

  it('updates the dataset view from the URL-backed dataset filter', async () => {
    mount('/datasets')
    expect(await screen.findByRole('row', { name: /Fixture A/ })).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Dataset'), { target: { value: 'demo-b' } })
    await waitFor(() => expect(screen.queryByRole('row', { name: /Fixture A/ })).toBeNull())
    expect(screen.getByRole('row', { name: /Fixture B/ })).toBeTruthy()
  })

  it('renders a chart and source rows from representation API data', async () => {
    const view = mount('/representations')
    expect(await screen.findByText('Raw payload size by representation')).toBeTruthy()
    expect(view.container.querySelector('svg.recharts-surface')).toBeTruthy()
    expect(screen.getAllByText('r1_compact').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Compression ratio').length).toBeGreaterThan(0)
  })

  it('explains a graph using its recorded rows and context', async () => {
    mount('/representations')
    expect(await screen.findByText('Raw payload size by representation')).toBeTruthy()
    fireEvent.click(screen.getAllByRole('button', { name: 'Explain this graph' })[0])
    expect(await screen.findByText(/Compares mean serialized representation payload size per window/)).toBeTruthy()
    expect(screen.getByText(/50 B to 100 B across 2 observations/)).toBeTruthy()
    expect(screen.getByText(/Payload excludes frame overhead/)).toBeTruthy()
  })

  it('honors representation and hypothesis deep links from global search', async () => {
    mount('/representations?representation=r1_compact')
    expect(await screen.findByRole('heading', { name: 'Selected representation · r1_compact' })).toBeTruthy()
    cleanup()
    mount('/experiments?hypothesis=H1')
    expect(await screen.findByText('Filtered to H1; clear the URL filter to see all hypotheses.')).toBeTruthy()
    expect(screen.getByText('Fixture hypothesis')).toBeTruthy()
  })

  it('filters artifacts from the URL search selection', async () => {
    mount('/artifacts?search=summary.json')
    expect(await screen.findByText('experiments/e3/summary.json')).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Filter artifacts'), { target: { value: 'missing.csv' } })
    await waitFor(() => expect(screen.queryByText('experiments/e3/summary.json')).toBeNull())
  })

  it('preserves the explicit unavailable state for decision traces', async () => {
    mount('/decision')
    expect(await screen.findByText('No versioned per-window traces are recorded for the matching runs.')).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Recorded run'), { target: { value: 'historic-run' } })
    expect(await screen.findByRole('heading', { name: 'Per-window decisions were not recorded for this historical run' })).toBeTruthy()
  })

  it('surfaces backend incompatibility reasons for selected runs', async () => {
    mount('/experiments')
    await screen.findByText('run-a')
    fireEvent.click(screen.getByLabelText('Select run run-a'))
    fireEvent.click(screen.getByLabelText('Select run run-b'))
    expect(await screen.findByText('not comparable')).toBeTruthy()
    expect(screen.getAllByText('Runs differ on required comparison conditions: dataset/task.').length).toBeGreaterThan(0)
  })

  it('shows comparable provenance and metric deltas when conditions match', async () => {
    comparisonMode = 'compatible'
    mount('/experiments')
    await screen.findByText('run-a')
    fireEvent.click(screen.getByLabelText('Select run run-a'))
    fireEvent.click(screen.getByLabelText('Select run run-b'))
    expect(await screen.findByRole('heading', { name: 'Experiment comparison' })).toBeTruthy()
    expect(await screen.findByText('Delta vs first selected run')).toBeTruthy()
    expect(await screen.findByText('{"run-a":0,"run-b":1}')).toBeTruthy()
  })

  it('renders API errors instead of substituting fixture metrics', async () => {
    vi.mocked(api.overview).mockRejectedValueOnce(new Error('fixture API failure'))
    mount('/datasets')
    expect(await screen.findByText('fixture API failure')).toBeTruthy()
  })

  it('opens global live search with Ctrl+K, navigates on Enter and closes with Escape', async () => {
    mountShell()
    fireEvent.keyDown(window, { key: 'k', ctrlKey: true })
    const input=screen.getByRole('searchbox')
    fireEvent.change(input,{target:{value:'PU'}})
    expect(await screen.findByRole('button',{name:/Paderborn PU/})).toBeTruthy()
    fireEvent.keyDown(input,{key:'Enter'})
    await waitFor(()=>expect(screen.getByTestId('location').textContent).toBe('/datasets?dataset=pu-v1'))
    fireEvent.keyDown(window,{key:'Escape'})
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('keeps the interface light and persists the sidebar preference', async () => {
    mountShell()
    expect(document.documentElement.dataset.theme).toBe('light')
    expect(screen.queryByRole('button', { name: /theme:/i })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Collapse sidebar' }))
    expect(document.querySelector('.app-shell')?.classList.contains('sidebar-collapsed')).toBe(true)
    expect(localStorage.getItem('reproute-sidebar-collapsed')).toBe('true')
  })

  it('shows a no-results state from the search API', async () => {
    vi.mocked(api.search).mockResolvedValueOnce({query:'no-hit',groups:[],total:0})
    mountShell()
    fireEvent.keyDown(window,{key:'k',ctrlKey:true})
    fireEvent.change(screen.getByRole('searchbox'),{target:{value:'no-hit'}})
    expect(await screen.findByText('No results found for “no-hit”.')).toBeTruthy()
  })

  it('groups policy names from documented policy families', () => {
    expect(classifyPolicyGroup('b4_best_single')).toBe('Baselines')
    expect(classifyPolicyGroup('kai_s1_v0')).toBe('RepRoute policies')
    expect(classifyPolicyGroup('kai_s1_cascade')).toBe('Experimental variants')
    expect(classifyPolicyGroup('oracle')).toBe('Oracle / upper bounds')
  })

  it('renders long backend descriptions in the text-card variant', () => {
    const description = 'loopback sockets, token-bucket pacing, same laptop as the DES (no Pi), 300 windows per rate'
    const view = render(<MetricCard label="Backend" value={description} variant="text"/>)
    const card = view.container.querySelector('.metric-card--text')
    expect(card?.textContent).toContain(description)
    expect(card?.querySelector('.metric-card__value')).toBeTruthy()
    expect(stylesheet).toContain('--font-description: 15px')
    expect(stylesheet).toContain('.metric-card--text .metric-card__value { font-size: var(--font-description)')
  })

  it('uses one calculated bar size for all grouped series and reserves axis-label space', () => {
    const groupedSize = categoryBarSize(8, 2)
    expect(groupedSize).toBe(categoryBarSize(8, 2))
    expect(groupedSize).toBeLessThan(categoryBarSize(8, 1))
    expect(CHART_MARGIN.bottom).toBeGreaterThanOrEqual(40)
    expect(stylesheet).toContain('.chart { width: 100%; height: 352px;')
  })

  it('keeps desktop and narrower viewport rules in the application stylesheet', () => {
    expect(stylesheet).toMatch(/max-width:\s*1180px/)
    expect(stylesheet).toMatch(/max-width:\s*760px/)
    expect(stylesheet).toMatch(/max-width:\s*900px[\s\S]*\.chart-grid\s*\{\s*grid-template-columns:\s*1fr/)
    expect(stylesheet).toMatch(/min-width:\s*720px/)
    expect(stylesheet).not.toContain('[data-theme="dark"]')
  })
})
