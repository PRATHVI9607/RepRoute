import { useEffect, useState } from 'react'
import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { Activity, Boxes, ChartNoAxesCombined, ChevronDown, CircleHelp, FlaskConical, Gauge, GitBranch, LayoutDashboard, Menu, Microscope, Network, PanelLeftClose, PanelLeftOpen, Play, Radio, Search, ShieldCheck, TableProperties, Timer, X } from 'lucide-react'
import { api } from '../services/api'
import type { SearchItem } from '../types/api'

const navGroups = [
  { title: 'DEMO', items: [{ to: '/', label: 'Research Overview', icon: LayoutDashboard }, { to: '/live', label: 'Live edge', icon: Radio }, { to: '/demo', label: 'Live Demo', icon: Play }, { to: '/bench', label: 'Evaluator Bench', icon: Microscope }, { to: '/shhs-replay', label: 'SHHS Replay', icon: Activity }] },
  { title: 'RESULTS', items: [{ to: '/certification', label: 'Certification Analysis', icon: ShieldCheck }, { to: '/results', label: 'Before / After', icon: ChartNoAxesCombined }, { to: '/selection', label: 'Selection & Cost', icon: ChartNoAxesCombined }, { to: '/network', label: 'Network & System', icon: Network }, { to: '/experiments', label: 'Experiments & Results', icon: TableProperties }] },
  { title: 'EXPLORE', items: [{ to: '/datasets', label: 'Datasets & Models', icon: Boxes }, { to: '/windows', label: '64 ms Window Analysis', icon: Timer }, { to: '/representations', label: 'Representation Lab', icon: FlaskConical }, { to: '/decision', label: 'Decision Inspector', icon: Gauge }, { to: '/artifacts', label: 'Research Artifacts', icon: GitBranch }] },
]
function SearchDialog({ close }: { close: () => void }) {
  const [value, setValue] = useState('')
  const [query, setQuery] = useState('')
  const [activeIndex, setActiveIndex] = useState(0)
  const navigate = useNavigate()
  useEffect(() => { const timer = window.setTimeout(() => setQuery(value.trim()), 180); return () => window.clearTimeout(timer) }, [value])
  const result = useQuery({ queryKey: ['global-search', query], queryFn: () => api.search(query), enabled: query.length > 0, staleTime: 15_000 })
  const flatResults = result.data?.groups.flatMap(group => group.items) ?? []
  const openResult = (item: SearchItem) => { close(); navigate(item.href) }
  return <div className="search-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) close() }}>
    <section className="search-dialog" role="dialog" aria-modal="true" aria-label="Search research">
      <div className="search-dialog-input"><Search size={20}/><input autoFocus role="searchbox" aria-label="Search datasets, experiments, representations, policies, artifacts and hypotheses" placeholder="Search RepRoute research…" value={value} onChange={event => { setValue(event.target.value); setActiveIndex(0) }} onKeyDown={event => { if (event.key === 'ArrowDown' && flatResults.length) { event.preventDefault(); setActiveIndex(index => (index + 1) % flatResults.length) } if (event.key === 'ArrowUp' && flatResults.length) { event.preventDefault(); setActiveIndex(index => (index - 1 + flatResults.length) % flatResults.length) } if (event.key === 'Enter' && flatResults[activeIndex]) { event.preventDefault(); openResult(flatResults[activeIndex]) } }}/><button type="button" className="search-close" onClick={close} aria-label="Close search"><X size={18}/></button></div>
      <div className="search-results" aria-live="polite">
        {!value.trim() && <p className="search-hint">Type to search live repository data. Press Escape to close.</p>}
        {query && result.isLoading && <p className="search-state">Searching the research registry…</p>}
        {query && result.isError && <p className="search-state search-error">Search unavailable: {(result.error as Error).message}</p>}
        {query && result.data?.groups.map(group => <div className="search-group" key={group.kind}><h3>{group.kind}<span>{group.total}</span></h3>{group.items.map(item => { const index = flatResults.findIndex(candidate => candidate.id === item.id); return <button className={`search-result ${index===activeIndex?'selected':''}`} type="button" key={item.id} onMouseEnter={() => setActiveIndex(index)} onClick={() => openResult(item)}><b>{item.title}</b><small>{item.subtitle}</small></button>})}</div>)}
        {query && result.data?.total === 0 && !result.isLoading && <p className="search-state">No results found for “{query}”.</p>}
      </div>
      <footer className="search-footer"><span><kbd>↑</kbd><kbd>↓</kbd> browse results</span><span><kbd>Enter</kbd> open result</span><span><kbd>Esc</kbd> close</span></footer>
    </section>
  </div>
}

function savedCollapsed(): boolean {
  try { return localStorage.getItem('reproute-sidebar-collapsed') === 'true' } catch { return false }
}

export function AppShell() {
  const health = useQuery({ queryKey: ['health'], queryFn: api.health, retry: 0, refetchInterval: 30_000 })
  const [searchOpen, setSearchOpen] = useState(false)
  const [collapsed, setCollapsed] = useState(savedCollapsed)
  const [mobileOpen, setMobileOpen] = useState(false)
  const status = health.isLoading ? 'CHECKING' : health.isError ? 'OFFLINE' : 'ONLINE'
  useEffect(() => { try { localStorage.setItem('reproute-sidebar-collapsed', String(collapsed)) } catch { /* preference stays in memory */ } }, [collapsed])
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') { event.preventDefault(); setSearchOpen(true) }
      if (event.key === 'Escape') { setSearchOpen(false); setMobileOpen(false) }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])
  return <div className={`app-shell ${collapsed ? 'sidebar-collapsed' : ''} ${mobileOpen ? 'mobile-nav-open' : ''}`}>
    {mobileOpen && <button type="button" className="sidebar-scrim" aria-label="Close navigation" onClick={() => setMobileOpen(false)}/>}
    <aside className="sidebar" aria-label="Main navigation">
      <div className="brand"><div className="brand-mark"><Activity size={19}/></div><div className="brand-copy"><b>RepRoute</b><small>EDGE–CLOUD RESEARCH</small></div><button type="button" className="sidebar-toggle" onClick={() => setCollapsed(value => !value)} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}>{collapsed ? <PanelLeftOpen size={17}/> : <PanelLeftClose size={17}/>}</button></div>
      <div className="workspace" title="Local repository"><div className="workspace-dot"/><div><b>Research workspace</b><small>Local repository</small></div><ChevronDown size={14}/></div>
      <nav>{navGroups.map(group => <div className="nav-group" key={group.title}><div className="nav-caption">{group.title}</div>{group.items.map(({ to, label, icon: Icon }) => <NavLink end={to === '/'} key={to} to={to} title={collapsed ? label : undefined} aria-label={label} onClick={() => setMobileOpen(false)} className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}><Icon size={18}/><span>{label}</span></NavLink>)}</div>)}</nav>
      <div className="sidebar-bottom"><div className="api-status"><span className={`live-dot ${status.toLowerCase()}`}/><span>Research API</span><span className="status-label">{status}</span></div><a className="help-link" href={api.docsUrl} target="_blank" rel="noreferrer" title={collapsed ? 'API documentation' : undefined}><CircleHelp size={17}/><span>API documentation</span></a></div>
    </aside>
    <main className="main-area"><header className="topbar"><button type="button" className="mobile-menu" aria-label="Open navigation" onClick={() => setMobileOpen(true)}><Menu size={19}/></button><div className="crumb">RepRoute <span>/</span> <b>Research workspace</b></div><div className="top-actions"><button className="search-box" type="button" onClick={() => setSearchOpen(true)} aria-label="Search research (Ctrl+K)"><Search size={17}/><span>Search research</span><kbd>Ctrl K</kbd></button><span className="avatar" aria-label="RepRoute workspace">RR</span></div></header><div className="page-content"><Outlet/></div></main>
    {searchOpen && <SearchDialog close={() => setSearchOpen(false)}/>}
  </div>
}
