import React, { lazy, Suspense } from 'react'
import ReactDOM from 'react-dom/client'
import type { Root } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { AppShell } from './layouts/AppShell'
import { ErrorBoundary } from './components/ErrorBoundary'
import { Loading } from './components/State'
import './styles.css'
const Demo = lazy(() => import('./pages/Demo').then(module => ({ default: module.Demo })))
const Overview = lazy(() => import('./pages/Overview').then(module => ({ default: module.Overview })))
const Section = lazy(() => import('./pages/Section').then(module => ({ default: module.Section })))
const WindowAnalysis = lazy(() => import('./pages/WindowAnalysis').then(module => ({ default: module.WindowAnalysis })))
const Results = lazy(() => import('./pages/Results').then(module => ({ default: module.Results })))
const LiveEdge = lazy(() => import('./pages/LiveEdge').then(module => ({ default: module.LiveEdge })))
const ShhsReplay = lazy(() => import('./pages/ShhsReplay').then(module => ({ default: module.ShhsReplay })))
const Bench = lazy(() => import('./pages/Bench').then(module => ({ default: module.Bench })))
const client = new QueryClient({ defaultOptions: { queries: { staleTime: 30_000, retry: 1, refetchOnWindowFocus: false } } })
declare global { interface Window { __reprouteRoot?: Root } }
function App() { return <ErrorBoundary><QueryClientProvider client={client}><BrowserRouter future={{v7_startTransition:true,v7_relativeSplatPath:true}}><Suspense fallback={<Loading/>}><Routes><Route element={<AppShell/>}><Route index element={<Overview/>}/><Route path="demo" element={<Demo/>}/><Route path="live" element={<LiveEdge/>}/><Route path="shhs-replay" element={<ShhsReplay/>}/><Route path="bench" element={<Bench/>}/><Route path="results" element={<Results/>}/><Route path="overview" element={<Navigate to="/" replace/>}/><Route path="datasets" element={<Section section="datasets"/>}/><Route path="windows" element={<WindowAnalysis/>}/><Route path="representations" element={<Section section="representations"/>}/><Route path="certification" element={<Section section="certification"/>}/><Route path="selection" element={<Section section="selection"/>}/><Route path="network" element={<Section section="network"/>}/><Route path="experiments" element={<Section section="experiments"/>}/><Route path="decision" element={<Section section="decision"/>}/><Route path="artifacts" element={<Section section="artifacts"/>}/><Route path="*" element={<Demo/>}/></Route></Routes></Suspense></BrowserRouter></QueryClientProvider></ErrorBoundary> }
window.__reprouteRoot ??= ReactDOM.createRoot(document.getElementById('root')!)
window.__reprouteRoot.render(<React.StrictMode><App/></React.StrictMode>)
